"""CRM connections: who is calling, who to call, may we call, what happened.

Two kinds of connection:

- ``api`` is two-way. The CRM implements five small endpoints (documented
  in docs/overview/voice-agent-crm-api): ``/ping``, ``/contact``,
  ``/leads``, ``/dial`` and ``/calls``.
- ``lead_intake`` only posts each finished call to a lead-capture URL as a
  flat JSON lead, for CRMs that have nothing but a "new lead" webhook.

Call results are queued in ``va_crm_deliveries`` and retried for about a
day, so a CRM outage or a restart here never loses a call. The outbound
permission check fails closed: if the CRM can't be reached, nobody is
rung.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import hmac
import ipaddress
import json
import logging
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any
from urllib.parse import urlsplit

from sqlalchemy.orm import Session

from .. import models
from ..database import (
    Appointment,
    Call,
    CallTurn,
    Contact,
    CrmConnection,
    CrmDelivery,
    Ticket,
    VoiceAgent,
    get_db,
)

logger = logging.getLogger(__name__)

TIMEOUT_S = 15.0
# An inbound caller hears ringing while we look them up.
LOOKUP_TIMEOUT_S = 2.0
# Wait after each failed attempt. The last one is roughly a day after the call.
RETRY_DELAYS_S: tuple[float, ...] = (30, 120, 600, 3600, 6 * 3600, 18 * 3600)
WORKER_POLL_S = 15.0
MAX_TRANSCRIPT_TURNS = 400

# Tests swap this for a client built on httpx.MockTransport.
_client_factory: Callable[[], Any] | None = None
_worker: asyncio.Task | None = None
_wake: asyncio.Event | None = None


class CrmError(RuntimeError):
    """The CRM could not be asked, or said no. ``permanent`` means sending
    the same thing again can't help."""

    def __init__(self, message: str, *, code: int | None = None, permanent: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.permanent = permanent


@dataclass
class DialDecision:
    allowed: bool
    reason: str | None = None
    do_not_call: bool = False
    # What to dial on the phone line instead of the number, when the CRM's
    # own call server authorises each call by address.
    destination: str | None = None


# ── HTTP ───────────────────────────────────────────────────────────────


def check_base_url(url: str) -> str:
    """Customer data goes to this address, so it must be HTTPS unless it
    stays on this machine or the local network."""
    url = (url or "").strip().rstrip("/")
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("The CRM address must start with https://")
    if parts.username or parts.password:
        raise ValueError("Put the key in the key field, not in the address.")
    if parts.scheme == "http":
        private = parts.hostname == "localhost"
        with contextlib.suppress(ValueError):
            private = private or ipaddress.ip_address(parts.hostname).is_private
        if not private:
            raise ValueError("The CRM address must use https:// because customer details are sent to it.")
    return url


def _client(timeout: float = TIMEOUT_S):
    if _client_factory is not None:
        return _client_factory()
    import httpx  # lazy

    return httpx.AsyncClient(timeout=timeout, follow_redirects=False)


async def _request(
    conn: CrmConnection, method: str, path: str, *, timeout: float = TIMEOUT_S, **kwargs: Any
) -> dict[str, Any]:
    headers = {"Accept": "application/json", "User-Agent": "voicebox-voice-agent", **kwargs.pop("headers", {})}
    if conn.kind == "api":
        headers["Authorization"] = f"Bearer {conn.secret or ''}"
    try:
        async with _client(timeout) as client:
            resp = await asyncio.wait_for(
                client.request(method, conn.base_url + path, headers=headers, **kwargs), timeout + 1
            )
    except Exception as exc:
        raise CrmError(f"Could not reach the CRM: {exc or type(exc).__name__}") from exc
    try:
        body = resp.json()
    except ValueError:
        body = None
    if not 200 <= resp.status_code < 300:
        said = body.get("error") if isinstance(body, dict) else None
        raise CrmError(
            f"The CRM answered {resp.status_code}" + (f": {str(said)[:300]}" if said else "."),
            code=resp.status_code,
            permanent=resp.status_code in (400, 413, 422),
        )
    return body if isinstance(body, dict) else {}


def connection_for(agent: VoiceAgent, db: Session) -> CrmConnection | None:
    if not agent.crm_connection_id:
        return None
    conn = db.query(CrmConnection).filter(CrmConnection.id == agent.crm_connection_id).first()
    return conn if conn is not None and conn.enabled else None


def _can(conn: CrmConnection | None, what: str) -> bool:
    if conn is None or conn.kind != "api":
        return False
    known = (conn.config or {}).get("capabilities")
    return not known or what in known


def _note_health(conn: CrmConnection, error: str | None, db: Session) -> None:
    if error is None:
        conn.last_ok_at, conn.last_error = datetime.utcnow(), None
    else:
        conn.last_error = error[:500]
    db.commit()


async def test(conn: CrmConnection, db: Session) -> models.CrmTestResponse:
    """Check the address and key. A lead-intake URL has no safe way to be
    tested without creating a lead, so only its settings are checked."""
    if conn.kind == "lead_intake":
        return models.CrmTestResponse(
            ok=True, detail="Saved. This kind of CRM is first contacted when a call finishes.", capabilities=["calls"]
        )
    try:
        body = await _request(conn, "GET", "/ping")
        if body.get("ok") is not True:
            raise CrmError("The address answered, but not like a voice agent CRM API. Check the address.")
    except CrmError as exc:
        _note_health(conn, str(exc), db)
        return models.CrmTestResponse(ok=False, detail=str(exc))
    capabilities = [str(c) for c in body.get("capabilities") or []]
    conn.config = {**(conn.config or {}), "capabilities": capabilities}
    _note_health(conn, None, db)
    return models.CrmTestResponse(
        ok=True, detail=f"Connected to {body.get('name') or 'the CRM'}.", capabilities=capabilities
    )


# ── Contacts in ────────────────────────────────────────────────────────


def apply_contact(contact: Contact, data: dict[str, Any], db: Session) -> None:
    """Copy what the CRM knows onto our contact. The CRM wins where it has a
    value; nothing here is blanked because the CRM left it out."""
    from . import voice_agent as core  # local: core imports this module

    contact.crm_contact_id = str(data["id"])[:200] if data.get("id") else contact.crm_contact_id
    if data.get("name"):
        contact.name = str(data["name"]).strip()[:200] or contact.name
    if data.get("company"):
        contact.company = str(data["company"])[:200]
    if data.get("notes"):
        contact.notes = str(data["notes"])[:4000]
    if data.get("language") in core.prompts.LANGUAGE_NAMES:
        contact.language = data["language"]
    if data.get("timezone"):
        with contextlib.suppress(ValueError):
            core._validate_timezone(str(data["timezone"]))
            contact.timezone = str(data["timezone"])
    custom = dict(data["custom"]) if isinstance(data.get("custom"), dict) else {}
    if data.get("email"):
        custom["email"] = data["email"]
    if custom:
        contact.custom_fields = core._clean_custom_fields({**(contact.custom_fields or {}), **custom})
    if data.get("consent") is not None:
        contact.consent = bool(data["consent"])
    db.commit()
    if data.get("do_not_call") and contact.phone != core.WITHHELD_PHONE:
        core.add_to_dnc(contact.phone, db, reason="Marked do-not-call in the CRM", source="crm")
        db.refresh(contact)


async def lookup(agent: VoiceAgent, phone: str, db: Session) -> dict[str, Any] | None:
    """Who is this number? None when unknown or when the CRM is slow: a
    caller must never wait on the CRM."""
    conn = connection_for(agent, db)
    if not _can(conn, "contact"):
        return None
    try:
        body = await _request(conn, "GET", "/contact", params={"phone": phone}, timeout=LOOKUP_TIMEOUT_S)
    except CrmError as exc:
        logger.warning("CRM lookup failed: %s", exc)
        _note_health(conn, str(exc), db)
        return None
    found = body.get("contact")
    return found if isinstance(found, dict) else None


async def may_dial(agent: VoiceAgent, contact: Contact, phone: str, call_id: str, db: Session) -> DialDecision:
    """Ask the CRM for permission immediately before ringing someone.
    Raises :class:`CrmError` when it can't be asked."""
    conn = connection_for(agent, db)
    if agent.crm_connection_id and conn is None:
        raise CrmError("This agent's CRM connection is switched off or missing.")
    if not _can(conn, "dial"):
        return DialDecision(allowed=True)
    body = await _request(
        conn,
        "POST",
        "/dial",
        json={"phone": phone, "contact_id": contact.crm_contact_id, "call_id": call_id, "agent": agent.name},
    )
    if not isinstance(body.get("allowed"), bool):
        raise CrmError("The CRM's answer to the dial request was not understood.")
    destination = str(body.get("destination") or "").strip()
    if destination and not re.fullmatch(r"[A-Za-z0-9_.+*#-]{1,128}", destination):
        raise CrmError("The CRM returned a dial destination that is not usable.")
    return DialDecision(
        allowed=body["allowed"],
        reason=str(body["reason"])[:300] if body.get("reason") else None,
        do_not_call=bool(body.get("do_not_call")),
        destination=destination or None,
    )


async def sync_leads(agent: VoiceAgent, db: Session, *, limit: int = 50) -> models.CrmSyncResponse:
    """Bring in the people the CRM wants called. Someone we already rang is
    only queued again once the CRM has that call's result and the agent's
    retry delay has passed, so a stuck delivery can't cause repeat calls."""
    from . import voice_agent as core

    conn = connection_for(agent, db)
    if not _can(conn, "leads"):
        raise CrmError("This agent has no CRM connection that can supply leads.")
    body = await _request(conn, "GET", "/leads", params={"limit": limit})
    _note_health(conn, None, db)
    added = updated = skipped = 0
    for lead in body.get("leads") or []:
        if not isinstance(lead, dict) or lead.get("do_not_call"):
            skipped += 1
            continue
        try:
            phone = core.normalize_phone(str(lead.get("phone") or ""))
        except ValueError:
            skipped += 1
            continue
        if core.is_blocked(phone, db):
            skipped += 1
            continue
        mine = db.query(Contact).filter(Contact.agent_id == agent.id, Contact.is_test.is_(False))
        contact = mine.filter(Contact.crm_contact_id == str(lead.get("id") or "")).first() if lead.get("id") else None
        contact = contact or mine.filter(Contact.phone.in_(core._written_forms(phone))).first()
        if contact is None:
            contact = Contact(id=str(uuid.uuid4()), agent_id=agent.id, name=phone, phone=phone, consent=False)
            db.add(contact)
            apply_contact(contact, lead, db)
            added += 1
            continue
        contact.phone = phone
        apply_contact(contact, lead, db)
        if contact.status in ("new", "callback", "calling", "do_not_call"):
            updated += 1
            continue
        last = db.query(Call).filter(Call.contact_id == contact.id).order_by(Call.started_at.desc()).first()
        rested = not contact.last_attempt_at or contact.last_attempt_at <= datetime.utcnow() - timedelta(
            hours=agent.retry_delay_hours
        )
        if rested and (last is None or last.crm_status == "delivered"):
            contact.status, contact.attempts, contact.next_attempt_at = "new", 0, None
            db.commit()
            updated += 1
        else:
            skipped += 1
    return models.CrmSyncResponse(added=added, updated=updated, skipped=skipped)


# ── Call results out ───────────────────────────────────────────────────


def _iso(value: datetime | None) -> str | None:
    return value.replace(tzinfo=UTC).isoformat() if value else None


def build_payload(call: Call, db: Session) -> dict[str, Any]:
    from . import voice_agent as core

    agent = db.query(VoiceAgent).filter(VoiceAgent.id == call.agent_id).first()
    contact = db.query(Contact).filter(Contact.id == call.contact_id).first()
    if agent is None or contact is None:
        raise CrmError("The agent or contact of this call was deleted.", permanent=True)
    withheld = contact.phone == core.WITHHELD_PHONE
    fields = dict(contact.custom_fields or {})
    turns = db.query(CallTurn).filter(CallTurn.call_id == call.id).order_by(CallTurn.created_at.asc()).all()
    spoken = [t for t in turns if t.role in ("agent", "customer") and t.text and t.text != "(hung up)"]
    return {
        "event": "call.ended",
        "call": {
            "id": call.id,
            "direction": call.direction,
            "outcome": call.outcome,
            "started_at": _iso(call.started_at),
            "ended_at": _iso(call.ended_at),
            "duration_seconds": max(0, int((call.ended_at - call.started_at).total_seconds()))
            if call.ended_at and call.started_at
            else 0,
            "turn_count": call.turn_count,
            "summary": call.summary,
            "score": call.score,
            "score_reason": call.score_reason,
            "analysis": call.analysis or {},
            "flags": call.flags or [],
        },
        "agent": {"id": agent.id, "name": agent.name, "mode": agent.mode},
        "contact": {
            "crm_id": contact.crm_contact_id,
            "name": contact.name,
            "phone": None if withheld else contact.phone,
            "email": fields.pop("email", None),
            "company": contact.company,
            "custom_fields": fields,
        },
        "do_not_call": call.outcome == "opt_out" or (not withheld and core.is_blocked(contact.phone, db)),
        "next_call_at": _iso(contact.next_attempt_at) if call.outcome == "callback" else None,
        "transcript": [
            {"role": t.role, "text": t.text[:2000], "at": _iso(t.created_at)} for t in spoken[:MAX_TRANSCRIPT_TURNS]
        ],
        "tickets": [
            {"id": t.id, "kind": t.kind, "priority": t.priority, "subject": t.subject}
            for t in db.query(Ticket).filter(Ticket.call_id == call.id).all()
        ],
        "appointments": [
            {
                "id": a.id,
                "starts_at": _iso(a.starts_at),
                "ends_at": _iso(a.ends_at),
                "timezone": a.timezone,
                "notes": a.notes,
            }
            for a in db.query(Appointment).filter(Appointment.call_id == call.id).all()
        ],
    }


def _as_lead(payload: dict[str, Any], source: str) -> dict[str, Any]:
    """The same call flattened to the fields every lead form understands."""
    call, contact = payload["call"], payload["contact"]
    lines = [f"Call by {payload['agent']['name']}: {str(call['outcome'] or 'ended').replace('_', ' ')}."]
    if payload["do_not_call"]:
        lines.append("DO NOT CALL: this person asked not to be contacted.")
    if call["summary"]:
        lines.append(call["summary"])
    if payload["next_call_at"]:
        lines.append(f"Asked to be called back at {payload['next_call_at']}.")
    lines += [f"Ticket: {t['subject']}" for t in payload["tickets"]]
    lines += [f"Appointment: {a['starts_at']} ({a['timezone']})" for a in payload["appointments"]]
    if payload["transcript"]:
        lines += ["", "Transcript:"]
        lines += [f"{'Agent' if t['role'] == 'agent' else 'Customer'}: {t['text']}" for t in payload["transcript"]]
    return {
        "external_id": call["id"],
        "name": contact["name"],
        "phone": contact["phone"],
        "email": contact["email"],
        "company": contact["company"],
        "source": source,
        "message": "\n".join(lines)[:4000],
    }


async def _send(conn: CrmConnection, payload: dict[str, Any]) -> None:
    if conn.kind == "api":
        await _request(conn, "POST", "/calls", json=payload)
        return
    cfg = models.CrmConnectionConfig.model_validate(
        {k: v for k, v in (conn.config or {}).items() if k in models.CrmConnectionConfig.model_fields}
    )
    lead = {k: v for k, v in _as_lead(payload, cfg.source).items() if v is not None}
    raw = json.dumps(lead, ensure_ascii=False).encode()
    headers = {"Content-Type": "application/json"}
    if cfg.auth == "header":
        headers[cfg.header_name] = conn.secret or ""
    elif cfg.auth == "hmac":
        headers[cfg.header_name] = hmac.new((conn.secret or "").encode(), raw, hashlib.sha256).hexdigest()
    await _request(conn, "POST", "", content=raw, headers=headers)


def queue_result(agent: VoiceAgent, call: Call, db: Session) -> CrmDelivery | None:
    """Put a finished call in the outbox and wake the sender."""
    if not agent.crm_connection_id:
        return None
    row = db.query(CrmDelivery).filter(CrmDelivery.call_id == call.id).first()
    if row is None:
        row = CrmDelivery(
            id=str(uuid.uuid4()),
            connection_id=agent.crm_connection_id,
            call_id=call.id,
            next_attempt_at=datetime.utcnow(),
        )
        db.add(row)
        call.crm_status = "pending"
        db.commit()
    start()
    return row


async def deliver_due(now: datetime | None = None) -> int:
    """Send every result whose time has come. Returns how many got through."""
    db = next(get_db())
    sent = 0
    try:
        now = now or datetime.utcnow()
        rows = (
            db.query(CrmDelivery)
            .filter(CrmDelivery.status == "pending", CrmDelivery.next_attempt_at <= now)
            .order_by(CrmDelivery.created_at.asc())
            .limit(50)
            .all()
        )
        for row in rows:
            conn = db.query(CrmConnection).filter(CrmConnection.id == row.connection_id).first()
            call = db.query(Call).filter(Call.id == row.call_id).first()
            if conn is not None and not conn.enabled:
                continue  # paused by the operator: keep it for later
            row.attempts += 1
            try:
                if conn is None or call is None:
                    raise CrmError("The CRM connection or the call was deleted.", permanent=True)
                await _send(conn, build_payload(call, db))
            except Exception as exc:
                known = exc if isinstance(exc, CrmError) else CrmError(f"{type(exc).__name__}: {exc}")
                if not isinstance(exc, CrmError):
                    logger.exception("CRM delivery %s failed unexpectedly", row.id)
                row.response_code, row.last_error = known.code, str(known)[:500]
                if known.permanent or row.attempts > len(RETRY_DELAYS_S):
                    row.status, row.next_attempt_at = "failed", None
                else:
                    row.next_attempt_at = datetime.utcnow() + timedelta(seconds=RETRY_DELAYS_S[row.attempts - 1])
                if conn is not None:
                    _note_health(conn, str(known), db)
                logger.warning("CRM delivery for call %s: %s", row.call_id, known)
            else:
                row.status, row.next_attempt_at, row.last_error, row.response_code = "delivered", None, None, 200
                _note_health(conn, None, db)
                sent += 1
            if call is not None:
                call.crm_status = row.status
            db.commit()
        return sent
    finally:
        db.close()


def retry_failed(connection_id: str, db: Session) -> int:
    """Put everything undelivered on this connection back at the front."""
    rows = (
        db.query(CrmDelivery)
        .filter(CrmDelivery.connection_id == connection_id, CrmDelivery.status != "delivered")
        .all()
    )
    for row in rows:
        row.status, row.attempts, row.next_attempt_at = "pending", 0, datetime.utcnow()
        call = db.query(Call).filter(Call.id == row.call_id).first()
        if call is not None:
            call.crm_status = "pending"
    db.commit()
    if rows:
        start()
    return len(rows)


def recover(db: Session) -> int:
    """After a restart: queue calls that ended but never reached the outbox."""
    queued = db.query(CrmDelivery.call_id)
    calls = db.query(Call).filter(Call.crm_status == "pending", Call.id.not_in(queued)).all()
    for call in calls:
        agent = db.query(VoiceAgent).filter(VoiceAgent.id == call.agent_id).first()
        if agent is not None:
            queue_result(agent, call, db)
    return len(calls)


def start() -> None:
    """Start the background sender, or wake it if it is already running."""
    global _worker, _wake
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    if _worker is None or _worker.done() or _worker.get_loop() is not loop:
        _wake = asyncio.Event()
        _worker = loop.create_task(_run(_wake), name="crm-deliveries")
    _wake.set()


async def stop() -> None:
    global _worker
    task, _worker = _worker, None
    if task is not None and not task.done():
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, Exception):
            await task


async def _run(wake: asyncio.Event) -> None:
    while True:
        wake.clear()
        try:
            await deliver_due()
        except Exception:
            logger.exception("CRM delivery pass failed")
        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(wake.wait(), WORKER_POLL_S)


# ── Admin ──────────────────────────────────────────────────────────────


def to_response(conn: CrmConnection, db: Session) -> models.CrmConnectionResponse:
    counts = {
        status: db.query(CrmDelivery).filter(CrmDelivery.connection_id == conn.id, CrmDelivery.status == status).count()
        for status in ("pending", "failed")
    }
    config = {k: v for k, v in (conn.config or {}).items() if k in models.CrmConnectionConfig.model_fields}
    return models.CrmConnectionResponse(
        id=conn.id,
        name=conn.name,
        kind=conn.kind,
        enabled=conn.enabled,
        base_url=conn.base_url,
        has_secret=bool(conn.secret),
        config=models.CrmConnectionConfig.model_validate(config),
        last_ok_at=conn.last_ok_at,
        last_error=conn.last_error,
        **counts,
    )


def save(
    data: models.CrmConnectionCreate | models.CrmConnectionUpdate, db: Session, conn: CrmConnection | None = None
) -> CrmConnection:
    changes = data.model_dump(exclude_unset=conn is not None)
    if changes.get("base_url"):
        changes["base_url"] = check_base_url(changes["base_url"])
    # A key belongs to the address it was issued for. Moving the connection
    # to another host without re-entering it would hand the key to that host.
    moved = (
        conn is not None
        and changes.get("base_url")
        and urlsplit(changes["base_url"]).netloc.lower() != urlsplit(conn.base_url).netloc.lower()
    )
    if moved and conn.secret and "secret" not in changes:
        raise ValueError("Enter the key again: the CRM address now points to a different server.")
    clash = db.query(CrmConnection).filter(CrmConnection.name == changes.get("name"))
    if changes.get("name") and clash.filter(CrmConnection.id != (conn.id if conn else "")).first():
        raise ValueError(f"A CRM connection named '{changes['name']}' already exists.")
    if conn is None:
        conn = CrmConnection(id=str(uuid.uuid4()))
        db.add(conn)
    for key, value in changes.items():
        if value is not None or key == "secret":
            setattr(conn, key, value)
    if conn.kind == "api" and not conn.secret:
        db.rollback()
        raise ValueError("Enter the key the CRM gave you for its voice agent API.")
    db.commit()
    db.refresh(conn)
    return conn


def delete(conn: CrmConnection, db: Session) -> None:
    using = db.query(VoiceAgent).filter(VoiceAgent.crm_connection_id == conn.id).all()
    if using:
        raise ValueError(f"Still used by: {', '.join(a.name for a in using)}. Change those agents first.")
    db.query(CrmDelivery).filter(CrmDelivery.connection_id == conn.id).delete(synchronize_session=False)
    db.delete(conn)
    db.commit()
