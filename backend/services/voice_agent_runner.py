"""Auto-dialer: one background loop per active outbound agent.

Each tick the loop reaps idle calls, counts the lines in use, and — while
the agent is active, inside its schedule window, and under
``max_concurrent_calls`` — dials the next contact (see
``voice_agent.pick_next_contact``). Conversations are driven elsewhere
(``live_call`` for phone lines, Twilio webhooks, ``POST /calls/{id}/turn`` /
the MCP tools for local ones), so the runner's job is pacing and hygiene:

- idle calls (no turn within ``idle_timeout``) are closed as ``no_answer``
  so a contact who never picked up gets retried instead of blocking the
  queue forever;
- when nothing is dialable the loop sleeps and re-checks; when nothing is
  *pending* either (every contact finished / exhausted) or the schedule
  window has closed, the agent is marked ``completed`` and the loop exits.

The local provider is one line — a person can only hold one handset —
so concurrency only applies to agents on a real phone line.

Every outbound call, from here, the API or MCP, goes through
:func:`place_call`, which is where the CRM gets its say.

State is in-memory: a restart drops running loops, and the agent's
``status`` row stays ``active`` so the UI offers "Resume".
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
import uuid
from datetime import timedelta

from ..database import Call, get_db
from . import crm, live_call, phone_lines, telephony, voice_agent as core

logger = logging.getLogger(__name__)

POLL_INTERVAL_S = 30.0
CALL_POLL_S = 2.0
# Ask the CRM for more people when fewer than this are ready to be called,
# but not more often than this.
LEADS_LOW = 10
LEADS_EVERY_S = 60.0
# A contact the CRM won't let us ring now is offered again after this.
REFUSED_RETRY = timedelta(hours=1)

_tasks: dict[str, asyncio.Task] = {}
_leads_checked: dict[str, float] = {}
_idle_timeout_s: float = float(core.DEFAULT_IDLE_TIMEOUT_S)


def is_running(agent_id: str) -> bool:
    task = _tasks.get(agent_id)
    return task is not None and not task.done()


def running_agent_ids() -> list[str]:
    return [aid for aid, t in _tasks.items() if not t.done()]


def start(agent_id: str, *, idle_timeout_s: float | None = None) -> None:
    """Start the loop for ``agent_id``. No-op if already running."""
    global _idle_timeout_s
    if idle_timeout_s is not None:
        _idle_timeout_s = idle_timeout_s
    if is_running(agent_id):
        return
    loop = asyncio.get_running_loop()
    task = loop.create_task(_run(agent_id), name=f"voice-agent-runner:{agent_id}")
    _tasks[agent_id] = task
    task.add_done_callback(lambda t: _tasks.pop(agent_id, None) if _tasks.get(agent_id) is t else None)
    logger.info("Voice agent %s: dialer started", agent_id)


async def stop(agent_id: str) -> None:
    task = _tasks.pop(agent_id, None)
    if task is None or task.done():
        return
    task.cancel()
    with contextlib.suppress(asyncio.CancelledError, Exception):
        await task
    logger.info("Voice agent %s: dialer stopped", agent_id)


async def stop_all() -> None:
    for agent_id in list(_tasks):
        await stop(agent_id)


async def warm_up(agent_id: str) -> None:
    """Load the models and voice the filler phrases before the first call."""
    db = next(get_db())
    try:
        agent = core.get_agent(agent_id, db)
        if agent is not None:
            if agent.provider == core.LINE:
                await live_call.load_models(agent, db)
            await core.ensure_filler_audio(agent, db)
    except Exception:
        logger.warning("Warm-up failed for agent %s", agent_id, exc_info=True)
    finally:
        db.close()


async def _run(agent_id: str) -> None:
    try:
        await warm_up(agent_id)
        while True:
            state, sleep_s = await _tick(agent_id)
            if state == "done":
                return
            await asyncio.sleep(sleep_s)
    except asyncio.CancelledError:
        raise
    except Exception:
        logger.exception("Voice agent %s: dialer crashed", agent_id)


async def _tick(agent_id: str) -> tuple[str, float]:
    """One scheduling pass. Returns ("done" | "busy" | "idle", seconds to sleep)."""
    db = next(get_db())
    try:
        agent = core.get_agent(agent_id, db)
        if agent is None or agent.status != "active":
            return "done", 0
        if agent.mode != "outbound_sales":
            # Inbound agents don't dial; nothing for the loop to do.
            return "done", 0

        window = core.within_schedule(agent)
        if window == "after":
            core.set_agent_status(agent_id, "completed", db)
            logger.info("Voice agent %s: schedule window closed, marking completed", agent_id)
            return "done", 0

        await _reap_idle_calls(agent, db)
        in_progress = core.count_in_progress_calls(agent_id, db)
        if window == "before":
            return ("busy", CALL_POLL_S) if in_progress else ("idle", POLL_INTERVAL_S)

        await _top_up_leads(agent, db)
        if agent.provider == core.LINE:
            capacity = min(agent.max_concurrent_calls - in_progress, phone_lines.free_lines(agent))
        else:
            capacity = (agent.max_concurrent_calls if agent.provider == "twilio" else 1) - in_progress
        dialed = 0
        while capacity > 0:
            contact = core.pick_next_contact(agent, db)
            if contact is None:
                break
            if not await _dial(agent, contact, db):
                # A misconfigured provider fails every dial; back off rather
                # than burning through the whole list.
                return "idle", POLL_INTERVAL_S
            dialed += 1
            capacity -= 1

        in_progress = core.count_in_progress_calls(agent_id, db)
        if in_progress:
            return "busy", CALL_POLL_S
        if dialed == 0 and not agent.crm_sync_leads and not core.has_pending_contacts(agent, db):
            core.set_agent_status(agent_id, "completed", db)
            logger.info("Voice agent %s: no contacts left, marking completed", agent_id)
            return "done", 0
        return "idle", POLL_INTERVAL_S
    finally:
        db.close()


class NotAllowedError(ValueError):
    """This contact may not be called right now."""


async def place_call(agent, contact, db, *, variant: str | None = None, client_plays: bool = False) -> core.TurnResult:
    """Check, open and dial one outbound call.

    Raises ``ValueError`` when this contact can't be called (try another)
    and :class:`telephony.ProviderError` when nobody can be right now: the
    line is down, or the CRM can't be asked."""
    destination = contact.phone
    call_id = str(uuid.uuid4())
    if agent.provider == core.LINE:
        why = phone_lines.problem(agent, db)
        if why is None and phone_lines.free_lines(agent) == 0:
            why = "Every line is in use."
        if why:
            raise telephony.ProviderError(why)
    if contact.phone == core.WITHHELD_PHONE:
        raise NotAllowedError("This caller withheld their number, so there is nothing to ring.")
    blocked = [n for n in core.own_numbers(agent, contact, db) if core.is_blocked(n, db)]
    if blocked:
        core.add_to_dnc(contact.phone, db, reason="Same number as a do-not-call entry", source="opt_out")
        raise NotAllowedError("This number is on the do-not-call list.")
    if (agent.provider or "local") != "local":
        phone = phone_lines.full_number(agent, contact, db)
        try:
            decision = await crm.may_dial(agent, contact, phone, call_id, db)
        except crm.CrmError as exc:
            raise telephony.ProviderError(f"Not calling without the CRM's go-ahead. {exc}") from exc
        if not decision.allowed:
            why = decision.reason or "no reason given"
            if decision.do_not_call:
                core.add_to_dnc(contact.phone, db, reason=f"CRM: {why}", source="crm")
            else:
                contact.next_attempt_at = core.utcnow() + REFUSED_RETRY
                db.commit()
            raise NotAllowedError(f"The CRM does not allow this call: {why}")
        destination = decision.destination or phone_lines.dialled_number(agent, contact, db)

    result = await core.start_outbound_call(
        agent, contact, db, client_plays=client_plays, variant=variant, call_id=call_id
    )
    try:
        dial = await telephony.get_provider(agent.provider).dial(
            call_id=result.call.id,
            to_number=destination,
            from_number=agent.from_number,
            machine_detection="DetectMessageEnd" if agent.voicemail_message else "Enable",
        )
    except telephony.ProviderError as exc:
        await core.end_call(result.call, "error", db, summary=f"Dial failed: {exc}")
        raise
    if dial.provider_call_id:
        result.call.provider_call_id = dial.provider_call_id
        db.commit()
    return result


async def _dial(agent, contact, db) -> bool:
    """Place a call for the dialer. False when dialling should pause."""
    try:
        await place_call(agent, contact, db)
    except ValueError as exc:
        logger.info("Voice agent %s: skipping %s (%s)", agent.id, contact.phone, exc)
    except telephony.ProviderError as exc:
        logger.error("Voice agent %s: dial failed for %s: %s", agent.id, contact.phone, exc)
        return False
    return True


async def _top_up_leads(agent, db) -> None:
    """Fetch more people from the CRM when the list runs low."""
    if not agent.crm_sync_leads or time.monotonic() - _leads_checked.get(agent.id, float("-inf")) < LEADS_EVERY_S:
        return
    if core.count_dialable(agent, db) >= LEADS_LOW:
        return
    _leads_checked[agent.id] = time.monotonic()
    try:
        got = await crm.sync_leads(agent, db)
        if got.added or got.updated:
            logger.info("Voice agent %s: %d new and %d updated leads", agent.id, got.added, got.updated)
    except crm.CrmError as exc:
        logger.warning("Voice agent %s: could not fetch leads: %s", agent.id, exc)


async def _reap_idle_calls(agent, db) -> None:
    """Close in-progress calls nobody has touched for ``idle_timeout``
    (never answered, or left over from a crash / restart). Live phone calls
    look after themselves."""
    cutoff = core.utcnow() - timedelta(seconds=_idle_timeout_s)
    stale = (
        db.query(Call)
        .filter(
            Call.agent_id == agent.id,
            Call.status == "in_progress",
            Call.direction != core.SIMULATION,
            Call.provider != core.LINE,
            Call.last_activity_at < cutoff,
        )
        .all()
    )
    for call in stale:
        logger.info("Voice agent call %s idle too long, closing as no_answer", call.id)
        try:
            await telephony.get_provider(agent.provider).hangup(call.provider_call_id)
        except Exception:
            logger.debug("hangup failed for %s", call.id, exc_info=True)
        await core.end_call(call, "no_answer", db)
