"""Phone lines: the connections agents make and take live calls on.

A :class:`~..database.PhoneLine` row describes a phone system; this module
keeps a driver running for each enabled one (:mod:`threecx` or
:mod:`sip`), answers what comes in with the line's agent, and places the
calls the dialer asks for. Every connected call is handed to a
:class:`~.live_call.LiveCall`.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import re
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Protocol

from sqlalchemy.orm import Session

from .. import models
from ..database import Call, Contact, PhoneLine, VoiceAgent, get_db
from . import crm, voice_agent as core
from .live_call import LiveCall, active as live_calls, wait_for_audio
from .phone_leg import CallLeg, DialError, IncomingCall
from .telephony import DialResult, ProviderError

logger = logging.getLogger(__name__)

# How long a caller may hear ringing while the greeting is being voiced.
# A long ring is better than picking up to silence.
ANSWER_WITHIN_S = 20.0
KIND_LABELS = {"threecx": "3CX", "sip": "SIP"}


class LineDriver(Protocol):
    """What a phone system connection provides. ``state`` is ``connecting``,
    ``ready`` or ``error``, with a plain-words ``detail``."""

    state: str
    detail: str | None

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    async def dial(self, destination: str, *, timeout: float) -> CallLeg: ...


@dataclass
class _Line:
    id: str
    name: str
    max_calls: int
    driver: LineDriver
    calls: set[asyncio.Task] = field(default_factory=set)
    dialling: dict[str, asyncio.Task] = field(default_factory=dict)  # by call id, until answered


_lines: dict[str, _Line] = {}
_background: set[asyncio.Task] = set()


# ── Settings ───────────────────────────────────────────────────────────


def validate(kind: str, config: models.PhoneLineConfig, secret: str | None) -> None:
    from . import sip, threecx

    if not secret:
        raise ValueError("Enter the 3CX API key." if kind == "threecx" else "Enter the SIP password.")
    (threecx if kind == "threecx" else sip).validate(config)


def _make_driver(row: PhoneLine, on_incoming: Callable[[IncomingCall], Awaitable[None]]) -> LineDriver:
    from . import sip, threecx

    config = models.PhoneLineConfig.model_validate(row.config or {})
    driver = threecx.ThreeCXLine if row.kind == "threecx" else sip.SipLine
    return driver(config, row.secret or "", on_incoming)


def to_response(row: PhoneLine) -> models.PhoneLineResponse:
    line = _lines.get(row.id)
    return models.PhoneLineResponse(
        id=row.id,
        name=row.name,
        kind=row.kind,
        enabled=row.enabled,
        config=models.PhoneLineConfig.model_validate(row.config or {}),
        has_secret=bool(row.secret),
        max_calls=row.max_calls,
        inbound_agent_id=row.inbound_agent_id,
        fallback_destination=row.fallback_destination,
        state=line.driver.state if line else "off",
        detail=line.driver.detail if line else None,
        active_calls=len(line.calls) if line else 0,
    )


def _server_of(kind: str, config: dict) -> str:
    return str(config.get("pbx_url" if kind == "threecx" else "server") or "").strip().rstrip("/").lower()


async def save(
    data: models.PhoneLineCreate | models.PhoneLineUpdate, db: Session, row: PhoneLine | None = None
) -> PhoneLine:
    changes = data.model_dump(exclude_unset=row is not None)
    kind = row.kind if row is not None else changes["kind"]
    moved = (
        row is not None
        and changes.get("config") is not None
        and _server_of(kind, changes["config"]) != _server_of(kind, row.config or {})
    )
    if moved and row.secret and "secret" not in changes:
        # The key belongs to the phone system it was issued by.
        raise ValueError("Enter the key or password again: this line now points to a different phone system.")
    config = models.PhoneLineConfig.model_validate(changes.get("config") or (row.config if row else None) or {})
    validate(kind, config, changes.get("secret", row.secret if row else None))
    clash = db.query(PhoneLine).filter(PhoneLine.name == changes.get("name"))
    if changes.get("name") and clash.filter(PhoneLine.id != (row.id if row else "")).first():
        raise ValueError(f"A phone line named '{changes['name']}' already exists.")
    agent_id = changes.get("inbound_agent_id")
    if agent_id and core.get_agent(agent_id, db) is None:
        raise ValueError("The agent chosen to answer this line no longer exists.")
    if changes.get("fallback_destination"):
        changes["fallback_destination"] = check_destination(changes["fallback_destination"])
    changes["config"] = config.model_dump()
    if row is None:
        row = PhoneLine(id=str(uuid.uuid4()))
        db.add(row)
    for key, value in changes.items():
        if value is not None or key in ("inbound_agent_id", "fallback_destination"):
            setattr(row, key, value)
    db.commit()
    db.refresh(row)
    # Only reconnect (which drops live calls) when the connection changed.
    connection = {"config", "secret", "enabled"}
    line = _lines.get(row.id)
    if line is None or (connection & data.model_fields_set):
        await restart(row.id)
    else:
        line.name, line.max_calls = row.name, row.max_calls
    return row


async def delete(row: PhoneLine, db: Session) -> None:
    using = db.query(VoiceAgent).filter(VoiceAgent.phone_line_id == row.id).all()
    if using:
        raise ValueError(f"Still used by: {', '.join(a.name for a in using)}. Change those agents first.")
    await _stop_line(row.id)
    db.delete(row)
    db.commit()


# ── Numbers ────────────────────────────────────────────────────────────


def check_destination(value: str) -> str:
    """An extension or number safe to put in a dial request."""
    value = re.sub(r"[\s()-]", "", value or "")
    if not re.fullmatch(r"\+?[A-Za-z0-9*#._]{1,64}", value):
        raise ValueError(f"'{value}' is not a number or extension that can be dialled.")
    return value


def dial_string(phone: str, config: models.PhoneLineConfig) -> str:
    """A contact's number the way this phone system wants it dialled."""
    if len(re.sub(r"\D", "", phone)) < 7:
        return phone  # an extension
    number = core.international(phone, config.country_code)
    if config.dial_format == "as_is":
        number = phone
    elif number.startswith("+"):
        number = {"plus": "+", "digits": "", "double_zero": "00"}[config.dial_format] + number[1:]
    return (config.dial_prefix or "") + number


def _config_of(agent: VoiceAgent, db: Session) -> models.PhoneLineConfig:
    row = db.query(PhoneLine).filter(PhoneLine.id == (agent.phone_line_id or "")).first()
    return models.PhoneLineConfig.model_validate((row.config if row else None) or {})


def full_number(agent: VoiceAgent, contact: Contact, db: Session) -> str:
    """The contact's number in international form, as the CRM knows it."""
    return core.international(contact.phone, _config_of(agent, db).country_code)


def dialled_number(agent: VoiceAgent, contact: Contact, db: Session) -> str:
    """The contact's number as this agent's phone system wants it."""
    return dial_string(contact.phone, _config_of(agent, db)) if agent.provider == core.LINE else contact.phone


# ── Running ────────────────────────────────────────────────────────────


async def start_all() -> None:
    db = next(get_db())
    try:
        _close_orphans(db)
        rows = db.query(PhoneLine).filter(PhoneLine.enabled.is_(True)).all()
        ids = [row.id for row in rows]
        answering = [
            agent.id
            for row in rows
            if (agent := core.get_agent(row.inbound_agent_id or "", db)) is not None and agent.status == "active"
        ]
    finally:
        db.close()
    if answering:
        # Agents that answer the phone pick up again after a restart, so get
        # them ready first; their lines ring in the meantime.
        _background.add(task := asyncio.create_task(_warm_up(answering)))
        task.add_done_callback(_background.discard)
    for line_id in ids:
        await restart(line_id)


async def _warm_up(agent_ids: list[str]) -> None:
    from . import voice_agent_runner as runner  # local: the runner imports this module

    for agent_id in agent_ids:
        await runner.warm_up(agent_id)


def _close_orphans(db: Session) -> None:
    """Calls that were live when the process died can't be picked up again.
    Close them, or their contacts would count as busy for ever."""
    for call in db.query(Call).filter(Call.provider == core.LINE, Call.status == "in_progress").all():
        call.status, call.stage, call.outcome, call.ended_at = "failed", "ended", "error", core.utcnow()
        call.summary = "Voicebox stopped while this call was in progress."
        contact = core.get_contact(call.contact_id, db)
        if contact is not None and contact.status == "calling":
            contact.status, contact.last_outcome = "new", "error"
    db.commit()


async def stop_all() -> None:
    for line_id in list(_lines):
        await _stop_line(line_id)


async def restart(line_id: str) -> None:
    """(Re)connect a line with its current settings, or stop it if disabled."""
    await _stop_line(line_id)
    db = next(get_db())
    try:
        row = db.query(PhoneLine).filter(PhoneLine.id == line_id).first()
        if row is None or not row.enabled:
            return
        line = _Line(row.id, row.name, row.max_calls, driver=None)  # type: ignore[arg-type]
        line.driver = _make_driver(row, lambda incoming: _on_incoming(line, incoming))
    finally:
        db.close()
    _lines[line_id] = line
    await line.driver.start()


async def _stop_line(line_id: str) -> None:
    line = _lines.pop(line_id, None)
    if line is None:
        return
    for task in list(line.calls):
        task.cancel()
    await asyncio.gather(*line.calls, return_exceptions=True)
    with contextlib.suppress(Exception):
        await line.driver.stop()


def _track(line: _Line, coro, name: str) -> asyncio.Task:
    task = asyncio.create_task(coro, name=name)
    line.calls.add(task)

    def _done(t: asyncio.Task) -> None:
        line.calls.discard(t)
        if not t.cancelled() and t.exception() is not None:
            logger.error("A call on %s failed", line.name, exc_info=t.exception())

    task.add_done_callback(_done)
    return task


def free_lines(agent: VoiceAgent) -> int:
    """How many more calls this agent's line can take right now."""
    line = _lines.get(agent.phone_line_id or "")
    if line is None or line.driver.state != "ready":
        return 0
    return max(0, line.max_calls - len(line.calls))


def problem(agent: VoiceAgent, db: Session) -> str | None:
    """Why this agent can't use its phone line, in words for the operator."""
    row = db.query(PhoneLine).filter(PhoneLine.id == (agent.phone_line_id or "")).first()
    if row is None:
        return "Choose a phone line for this agent first."
    if not row.enabled:
        return f"The phone line '{row.name}' is switched off."
    line = _lines.get(row.id)
    if line is None or line.driver.state != "ready":
        why = (line.driver.detail if line else None) or "it is still connecting"
        return f"The phone line '{row.name}' is not connected: {why}"
    return None


def claim_inbound(agent: VoiceAgent, db: Session) -> None:
    """Starting a support agent makes it the one who answers its line."""
    row = db.query(PhoneLine).filter(PhoneLine.id == (agent.phone_line_id or "")).first()
    if row is None or agent.mode == core.prompts.MODE_OUTBOUND_SALES or row.inbound_agent_id == agent.id:
        return
    other = core.get_agent(row.inbound_agent_id, db) if row.inbound_agent_id else None
    if other is not None:
        raise ValueError(f"'{other.name}' already answers the phone line '{row.name}'. Change that on the line first.")
    row.inbound_agent_id = agent.id
    db.commit()


# ── Incoming ───────────────────────────────────────────────────────────


async def _on_incoming(line: _Line, incoming: IncomingCall) -> None:
    _track(line, _answer(line, incoming), f"incoming:{line.name}")


async def _answer(line: _Line, incoming: IncomingCall) -> None:
    db = next(get_db())
    leg: CallLeg | None = None
    started: core.TurnResult | None = None
    try:
        row = db.query(PhoneLine).filter(PhoneLine.id == line.id).first()
        agent = core.get_agent(row.inbound_agent_id, db) if row is not None and row.inbound_agent_id else None
        if agent is None or agent.status != "active" or agent.provider != core.LINE or len(line.calls) > line.max_calls:
            logger.info("%s: no agent free to answer", line.name)
            await incoming.reject(row.fallback_destination if row else None)
            return
        try:
            contact = await _identify(agent, incoming, row, db)
            started = await core.start_inbound_call(agent, contact, db)
            # Let it ring while the greeting is voiced, so answering is not
            # followed by dead air.
            if started.generation_ids:
                await _first_of(wait_for_audio(started.generation_ids[0]), incoming.gone.wait())
            if incoming.gone.is_set():
                await core.end_call(started.call, "no_answer", db, summary="The caller hung up before we answered.")
                return
            leg = await incoming.answer()
        except Exception:
            logger.exception("%s: could not answer", line.name)
            if started is not None:
                await core.end_call(started.call, "error", db, summary="The call could not be answered.")
            with contextlib.suppress(Exception):
                await incoming.reject(row.fallback_destination)
            return
        started.call.provider_call_id = started.call.id
        db.commit()
        live = _live_call(agent, contact, started, leg, row)
    finally:
        db.close()
    await live.run()


async def _first_of(*aws) -> None:
    tasks = [asyncio.create_task(a) for a in aws]
    await asyncio.wait(tasks, timeout=ANSWER_WITHIN_S, return_when=asyncio.FIRST_COMPLETED)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def _identify(agent: VoiceAgent, incoming: IncomingCall, row: PhoneLine, db: Session) -> Contact:
    """The caller as a contact: known here, known to the CRM, or new."""
    country = (row.config or {}).get("country_code")
    try:
        phone = core.international(core.normalize_phone(incoming.number or ""), country)
    except ValueError:
        phone = _extension(incoming.number)
    if phone is None:
        contact = Contact(
            id=str(uuid.uuid4()),
            agent_id=agent.id,
            name=core.WITHHELD_PHONE,
            phone=core.WITHHELD_PHONE,
            consent=True,
        )
        db.add(contact)
        db.commit()
        return contact
    forms = core._written_forms(phone)
    if country and phone.startswith(f"+{country}"):
        forms.add("0" + phone[len(country) + 1 :])
    contact = db.query(Contact).filter(Contact.agent_id == agent.id, Contact.phone.in_(forms)).first()
    if contact is None:
        # A name that is only the number again tells us nothing.
        name = (incoming.name or "").strip()
        name = name if re.search(r"[^\W\d_]{2}", name) else ""
        contact = Contact(id=str(uuid.uuid4()), agent_id=agent.id, name=name or phone, phone=phone, consent=True)
        db.add(contact)
        db.commit()
    known = await crm.lookup(agent, phone, db)
    if known is not None:
        crm.apply_contact(contact, known, db)
    return contact


def _extension(number: str | None) -> str | None:
    """Colleagues ringing from an internal extension, e.g. 101."""
    number = (number or "").strip()
    return number if re.fullmatch(r"\d{2,6}", number) else None


def _live_call(agent: VoiceAgent, contact: Contact, started: core.TurnResult, leg: CallLeg, row: PhoneLine) -> LiveCall:
    config = models.PhoneLineConfig.model_validate(row.config or {})
    transfer_to = None
    if agent.transfer_number:
        with contextlib.suppress(ValueError):
            transfer_to = dial_string(check_destination(agent.transfer_number), config)
    return LiveCall(
        started.call.id,
        leg,
        opening_ids=started.generation_ids,
        opening_turn_id=started.agent_turn.id if started.agent_turn else None,
        language=core._reply_language(agent, contact),
        outbound=started.call.direction == "outbound",
        transfer_to=transfer_to,
        fillers=agent.filler_audio,
    )


# ── Outgoing ───────────────────────────────────────────────────────────


class LineProvider:
    """The dialer's view of phone lines. ``dial`` returns as soon as the call
    is being placed; ringing, talking and hanging up happen on their own."""

    name = core.LINE

    async def dial(
        self, *, call_id: str, to_number: str, from_number: str | None, machine_detection: str = "Enable"
    ) -> DialResult:
        db = next(get_db())
        try:
            call = core.get_call(call_id, db)
            agent = core.get_agent(call.agent_id, db) if call is not None else None
            if agent is None:
                raise ProviderError("The call's agent no longer exists.")
            why = problem(agent, db)
            if why:
                raise ProviderError(why)
            line = _lines[agent.phone_line_id]
            if len(line.calls) >= line.max_calls:
                raise ProviderError(f"All {line.max_calls} lines on '{line.name}' are in use.")
            row = db.query(PhoneLine).filter(PhoneLine.id == line.id).first()
            config = models.PhoneLineConfig.model_validate(row.config or {})
        finally:
            db.close()
        line.dialling[call_id] = _track(
            line, _place(line, call_id, to_number, config.ring_timeout_s), f"outgoing:{line.name}"
        )
        return DialResult(provider_call_id=call_id, remote_audio=True)

    async def hangup(self, provider_call_id: str | None) -> None:
        live = live_calls.get(provider_call_id or "")
        if live is not None:
            await live.stop()
        for line in _lines.values():
            if ringing := line.dialling.get(provider_call_id or ""):
                ringing.cancel()

    async def send_sms(self, *, to_number: str, from_number: str | None, body: str) -> str | None:
        raise ProviderError("Text messages can't be sent over a phone line.")


async def _place(line: _Line, call_id: str, destination: str, ring_timeout: float) -> None:
    try:
        leg = await line.driver.dial(destination, timeout=ring_timeout)
    except asyncio.CancelledError:
        await _close(call_id, "error", "This call was stopped while it was ringing.")
        raise
    except Exception as exc:
        outcome = exc.outcome if isinstance(exc, DialError) else "error"
        if not isinstance(exc, DialError):
            logger.exception("%s: dialling failed", line.name)
        await _close(call_id, outcome, str(exc) or type(exc).__name__)
        return
    finally:
        line.dialling.pop(call_id, None)
    db = next(get_db())
    try:
        call = core.get_call(call_id, db)
        if call is None or call.status != "in_progress":
            await leg.hangup()  # cancelled by the operator while ringing
            return
        agent, contact = core.get_agent(call.agent_id, db), core.get_contact(call.contact_id, db)
        opening = next((t for t in core.get_turns(call_id, db) if t.role == "agent"), None)
        started = core.TurnResult(
            call=call,
            agent_turn=opening,
            customer_turn=None,
            ended=False,
            outcome=None,
            generation_ids=list(opening.generation_ids or []) if opening else [],
        )
        row = db.query(PhoneLine).filter(PhoneLine.id == line.id).first()
        live = _live_call(agent, contact, started, leg, row)
    finally:
        db.close()
    await live.run()


async def _close(call_id: str, outcome: str, why: str) -> None:
    db = next(get_db())
    try:
        call = core.get_call(call_id, db)
        if call is not None and call.status == "in_progress":
            await core.end_call(call, outcome, db, summary=why)
    finally:
        db.close()
