"""CRM connections against a stand-in CRM that follows the published contract
(docs: overview/voice-agent-crm-api)."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
from datetime import timedelta

import httpx
import pytest

from backend import models
from backend.database.models import Call, Contact, CrmDelivery
from backend.services import crm, telephony, voice_agent as core, voice_agent_runner as runner
from backend.tests.conftest import _contact

KEY = "k" * 32


class FakeCrm:
    def __init__(self) -> None:
        self.contacts: list[dict] = []
        self.dial_answer: dict = {"allowed": True}
        self.calls: dict[str, dict] = {}
        self.requests: list[httpx.Request] = []
        self.capabilities = ["contact", "leads", "dial", "calls"]
        self.failing: int | None = None  # answer every request with this status
        self.down = False

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.down:
            raise httpx.ConnectError("connection refused")
        if self.failing:
            return httpx.Response(self.failing, json={"error": "no luck"})
        if request.url.path == "/intake":
            return httpx.Response(201, json={"ok": True})
        if request.headers.get("authorization") != f"Bearer {KEY}":
            return httpx.Response(401, json={"error": "Unknown key"})
        path = request.url.path.removeprefix("/voice")
        if path == "/ping":
            return httpx.Response(200, json={"ok": True, "name": "Test CRM", "capabilities": self.capabilities})
        if path == "/contact":
            wanted = request.url.params["phone"]
            found = next((c for c in self.contacts if c["phone"] == wanted), None)
            return httpx.Response(200, json={"contact": found})
        if path == "/leads":
            return httpx.Response(200, json={"leads": self.contacts[: int(request.url.params["limit"])]})
        if path == "/dial":
            return httpx.Response(200, json=self.dial_answer)
        if path == "/calls":
            body = json.loads(request.content)
            self.calls[body["call"]["id"]] = body
            return httpx.Response(200, json={"ok": True})
        return httpx.Response(404)


@pytest.fixture
def server(monkeypatch):
    fake = FakeCrm()
    monkeypatch.setattr(crm, "_client_factory", lambda: httpx.AsyncClient(transport=httpx.MockTransport(fake)))
    monkeypatch.setattr(crm, "start", lambda: None)  # tests send deliveries themselves
    return fake


@pytest.fixture
def conn(db, server):
    return crm.save(
        models.CrmConnectionCreate(name="CRM", kind="api", base_url="https://crm.example.com/voice/", secret=KEY), db
    )


@pytest.fixture
def linked(db, agent, conn):
    agent.crm_connection_id = conn.id
    db.commit()
    return agent


def _finished_call(db, agent, contact, **kw) -> Call:
    values = {"outcome": "interested", "status": "completed", "direction": "outbound", "provider": "local"}
    call = Call(id=f"call-{contact.phone}", agent_id=agent.id, contact_id=contact.id, **{**values, **kw})
    call.started_at, call.ended_at = core.utcnow() - timedelta(seconds=95), core.utcnow()
    db.add(call)
    db.commit()
    return call


def test_checks_the_address_and_key(db, conn, server):
    result = asyncio.run(crm.test(conn, db))
    assert (result.ok, result.capabilities) == (True, server.capabilities)
    assert conn.last_ok_at
    assert conn.last_error is None
    conn.secret = "wrong"
    result = asyncio.run(crm.test(conn, db))
    assert not result.ok
    assert "401" in result.detail
    assert "Unknown key" in result.detail


@pytest.mark.parametrize(
    "url", ["http://crm.example.com", "ftp://x", "crm.example.com", "https://me:pw@crm.example.com"]
)
def test_customer_data_needs_a_safe_address(url):
    with pytest.raises(ValueError, match=r"https|key field"):
        crm.check_base_url(url)


@pytest.mark.parametrize("url", ["http://localhost:3000/", "http://192.168.1.5/api", "https://crm.example.com"])
def test_local_addresses_may_use_http(url):
    assert crm.check_base_url(url) == url.rstrip("/")


def test_key_is_not_carried_over_to_another_server(db, conn):
    with pytest.raises(ValueError, match="key again"):
        crm.save(models.CrmConnectionUpdate(base_url="https://elsewhere.example.net"), db, conn)
    crm.save(models.CrmConnectionUpdate(base_url="https://elsewhere.example.net", secret="new"), db, conn)
    assert conn.secret == "new"


def test_lookup_fills_in_the_contact(db, linked, server):
    server.contacts = [
        {
            "id": 42,
            "name": "Priya Shah",
            "phone": "+447700900001",
            "email": "priya@example.com",
            "company": "Shah Ltd",
            "language": "de",
            "timezone": "Europe/Berlin",
            "notes": "Prefers mornings",
            "consent": True,
            "custom": {"plan": "gold"},
        }
    ]
    contact = _contact(db, linked, name="+447700900001")
    crm.apply_contact(contact, asyncio.run(crm.lookup(linked, contact.phone, db)), db)
    assert (contact.crm_contact_id, contact.name, contact.language) == ("42", "Priya Shah", "de")
    assert (contact.timezone, contact.consent) == ("Europe/Berlin", True)
    assert contact.custom_fields == {"plan": "gold", "email": "priya@example.com"}
    # A thinner answer later on doesn't wipe what we have.
    crm.apply_contact(contact, {"id": 42, "timezone": "Mars/Base", "consent": None}, db)
    assert (contact.name, contact.timezone, contact.consent) == ("Priya Shah", "Europe/Berlin", True)


def test_lookup_never_stops_a_call(db, linked, server):
    server.down = True
    assert asyncio.run(crm.lookup(linked, "+447700900001", db)) is None


def test_do_not_call_in_the_crm_blocks_the_number_here(db, linked):
    contact = _contact(db, linked)
    crm.apply_contact(contact, {"id": "1", "do_not_call": True}, db)
    assert core.is_blocked(contact.phone, db)
    assert contact.status == "do_not_call"


def test_leads_are_imported_once(db, linked, server):
    core.add_to_dnc("+447700900005", db, reason="asked", source="opt_out")
    server.contacts = [
        {"id": "a", "name": "Ann", "phone": "+447700900003"},
        {"id": "b", "name": "Bob", "phone": "+447700900004", "do_not_call": True},
        {"id": "c", "name": "Cat", "phone": "+447700900005"},
        {"id": "d", "name": "Dan", "phone": "not a number"},
    ]
    first = asyncio.run(crm.sync_leads(linked, db))
    assert (first.added, first.updated, first.skipped) == (1, 0, 3)
    second = asyncio.run(crm.sync_leads(linked, db))
    assert (second.added, second.updated) == (0, 1)
    assert [c.name for c in db.query(Contact).filter(Contact.agent_id == linked.id)] == ["Ann"]


def test_nobody_is_called_again_until_the_crm_has_the_last_result(db, linked, server):
    server.contacts = [{"id": "a", "name": "Ann", "phone": "+447700900003"}]
    asyncio.run(crm.sync_leads(linked, db))
    contact = db.query(Contact).filter(Contact.crm_contact_id == "a").one()
    call = _finished_call(db, linked, contact, crm_status="pending")
    contact.status, contact.last_attempt_at = "completed", core.utcnow() - timedelta(days=30)
    db.commit()
    assert asyncio.run(crm.sync_leads(linked, db)).skipped == 1
    call.crm_status = "delivered"
    db.commit()
    assert asyncio.run(crm.sync_leads(linked, db)).updated == 1
    db.refresh(contact)
    assert contact.status == "new"


def test_result_is_delivered_with_the_whole_story(db, linked, server):
    contact = _contact(db, linked, crm_contact_id=None, custom_fields={"email": "jane@example.com", "plan": "gold"})
    call = _finished_call(db, linked, contact, summary="Wants a survey.")
    for role, text in (("agent", "Hello"), ("customer", "Yes please"), ("tool", "internal")):
        core._add_turn(call, role, text, db)
    crm.queue_result(linked, call, db)
    crm.queue_result(linked, call, db)  # queuing twice still sends once
    assert asyncio.run(crm.deliver_due()) == 1
    assert asyncio.run(crm.deliver_due()) == 0
    sent = server.calls[call.id]
    assert sent["event"] == "call.ended"
    assert (sent["call"]["outcome"], sent["call"]["summary"]) == ("interested", "Wants a survey.")
    assert 90 <= sent["call"]["duration_seconds"] <= 100
    assert sent["call"]["ended_at"].endswith("+00:00")
    assert (sent["contact"]["email"], sent["contact"]["custom_fields"]) == ("jane@example.com", {"plan": "gold"})
    assert [t["role"] for t in sent["transcript"]] == ["agent", "customer"]
    assert sent["do_not_call"] is False
    db.refresh(call)
    assert call.crm_status == "delivered"


def test_opt_out_reaches_the_crm(db, linked, server):
    call = _finished_call(db, linked, _contact(db, linked), outcome="opt_out")
    crm.queue_result(linked, call, db)
    asyncio.run(crm.deliver_due())
    assert server.calls[call.id]["do_not_call"] is True


def test_outage_is_retried_and_rejection_is_not(db, linked, server):
    call = _finished_call(db, linked, _contact(db, linked))
    row = crm.queue_result(linked, call, db)
    server.down = True
    now = core.utcnow()
    for delay in crm.RETRY_DELAYS_S:
        now += timedelta(days=2)
        assert asyncio.run(crm.deliver_due(now)) == 0
        db.refresh(row)
        assert row.status == "pending"
        assert abs((row.next_attempt_at - core.utcnow()).total_seconds() - delay) < 5
    asyncio.run(crm.deliver_due(now + timedelta(days=2)))
    db.refresh(row)
    assert row.status == "failed", "gives up in the end"
    server.down = False
    assert crm.retry_failed(linked.crm_connection_id, db) == 1
    assert asyncio.run(crm.deliver_due()) == 1

    other = _finished_call(db, linked, _contact(db, linked, phone="+447700900008"))
    row = crm.queue_result(linked, other, db)
    server.failing = 422
    asyncio.run(crm.deliver_due())
    db.refresh(row)
    assert (row.status, row.response_code) == ("failed", 422)


def test_results_wait_while_the_connection_is_switched_off(db, linked, conn, server):
    crm.queue_result(linked, _finished_call(db, linked, _contact(db, linked)), db)
    conn.enabled = False
    db.commit()
    assert asyncio.run(crm.deliver_due()) == 0
    conn.enabled = True
    db.commit()
    assert asyncio.run(crm.deliver_due()) == 1


def test_calls_that_ended_in_a_crash_are_queued_at_start(db, linked):
    _finished_call(db, linked, _contact(db, linked), crm_status="pending")
    assert crm.recover(db) == 1
    assert crm.recover(db) == 0
    assert db.query(CrmDelivery).count() == 1


@pytest.mark.parametrize("auth", ["none", "header", "hmac"])
def test_lead_intake_posts_a_flat_lead(db, agent, server, auth):
    config = models.CrmConnectionConfig(auth=auth, header_name="x-api-key", source="Voice agent")
    data = models.CrmConnectionCreate(
        name="Intake", kind="lead_intake", base_url="https://crm.example.com/intake", secret=KEY, config=config
    )
    agent.crm_connection_id = crm.save(data, db).id
    db.commit()
    call = _finished_call(db, agent, _contact(db, agent), outcome="opt_out", summary="Not interested.")
    crm.queue_result(agent, call, db)
    assert asyncio.run(crm.deliver_due()) == 1
    request = server.requests[-1]
    lead = json.loads(request.content)
    assert (lead["external_id"], lead["phone"], lead["source"]) == (call.id, "+447700900001", "Voice agent")
    assert "DO NOT CALL" in lead["message"]
    expected = {
        "none": None,
        "header": KEY,
        "hmac": hmac.new(KEY.encode(), request.content, hashlib.sha256).hexdigest(),
    }[auth]
    assert request.headers.get("x-api-key") == expected


# ── Permission to dial ─────────────────────────────────────────────────


class Dialler:
    """Stands in for a phone provider and records what it was asked to ring."""

    name = "twilio"

    def __init__(self) -> None:
        self.rang: list[str] = []

    async def dial(self, *, call_id, to_number, from_number, machine_detection="Enable"):
        self.rang.append(to_number)
        return telephony.DialResult(provider_call_id="p-1", remote_audio=True)

    async def hangup(self, provider_call_id):
        pass


@pytest.fixture
def dialler(monkeypatch, linked, db, fake_llm, fake_tts):
    fake = Dialler()
    monkeypatch.setattr(telephony, "get_provider", lambda name: fake)
    linked.provider = "twilio"
    db.commit()
    return fake


def test_crm_is_asked_before_every_call(db, linked, server, dialler):
    contact = _contact(db, linked)
    result = asyncio.run(runner.place_call(linked, contact, db))
    asked = json.loads(next(r for r in server.requests if r.url.path.endswith("/dial")).content)
    assert asked == {"phone": contact.phone, "contact_id": None, "call_id": result.call.id, "agent": linked.name}
    assert dialler.rang == [contact.phone]


def test_crm_can_name_what_to_dial(db, linked, server, dialler):
    server.dial_answer = {"allowed": True, "destination": "call-1b2c"}
    asyncio.run(runner.place_call(linked, _contact(db, linked), db))
    assert dialler.rang == ["call-1b2c"]


@pytest.mark.parametrize("bad", ["sip:x@evil.example", "a b", "x\r\nVia: y", "é"])
def test_unusable_destinations_are_refused(db, linked, server, dialler, bad):
    server.dial_answer = {"allowed": True, "destination": bad}
    with pytest.raises(telephony.ProviderError, match="not usable"):
        asyncio.run(runner.place_call(linked, _contact(db, linked), db))
    assert dialler.rang == []


@pytest.mark.parametrize("do_not_call", [False, True])
def test_crm_refusal_is_final(db, linked, server, dialler, do_not_call):
    server.dial_answer = {"allowed": False, "reason": "Consent withdrawn", "do_not_call": do_not_call}
    contact = _contact(db, linked)
    with pytest.raises(runner.NotAllowedError, match="Consent withdrawn"):
        asyncio.run(runner.place_call(linked, contact, db))
    assert dialler.rang == []
    assert db.query(Call).count() == 0
    assert core.is_blocked(contact.phone, db) is do_not_call
    assert do_not_call or contact.next_attempt_at > core.utcnow()


@pytest.mark.parametrize("trouble", ["down", "error", "nonsense", "disabled"])
def test_nobody_is_rung_without_the_crms_answer(db, linked, conn, server, dialler, trouble):
    server.down = trouble == "down"
    server.failing = 500 if trouble == "error" else None
    if trouble == "nonsense":
        server.dial_answer = {"allowed": "yes"}
    if trouble == "disabled":
        conn.enabled = False
        db.commit()
    with pytest.raises(telephony.ProviderError, match="go-ahead"):
        asyncio.run(runner.place_call(linked, _contact(db, linked), db))
    assert dialler.rang == []


def test_blocked_and_withheld_numbers_are_never_rung(db, linked, server, dialler):
    blocked = _contact(db, linked)
    core.add_to_dnc(blocked.phone, db, reason="asked", source="opt_out")
    withheld = Contact(id="w", agent_id=linked.id, name="?", phone=core.WITHHELD_PHONE, consent=True)
    db.add(withheld)
    db.commit()
    for contact in (blocked, withheld):
        with pytest.raises(runner.NotAllowedError):
            asyncio.run(runner.place_call(linked, contact, db))
    assert dialler.rang == []
