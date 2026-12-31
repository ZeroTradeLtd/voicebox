"""The settings API for phone lines and CRM connections."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.database.models import CrmDelivery, PhoneLine
from backend.services import crm, live_call, phone_lines, voice_agent as core
from backend.tests.conftest import _agent_payload
from backend.tests.test_phone_calls import Exchange

SIP = {"name": "Office", "kind": "sip", "secret": "pw", "config": {"server": "pbx.example.com", "username": "601"}}
CRM = {"name": "CRM", "base_url": "https://crm.example.com/voice", "secret": "key-1"}


@pytest.fixture
def client(db, fake_llm, fake_tts, monkeypatch):
    import backend.routes.voice_agent as agents
    import backend.routes.voice_agent_connections as connections
    from backend.database import get_db as current

    monkeypatch.setattr(phone_lines, "_make_driver", lambda row, on_incoming: Exchange(on_incoming))
    monkeypatch.setattr(crm, "start", lambda: None)
    app = FastAPI()
    for module in (agents, connections):
        app.include_router(module.router)
        app.dependency_overrides[module.get_db] = current
    with TestClient(app) as c:
        yield c
    phone_lines._lines.clear()


def test_phone_line_life_cycle(client):
    line = client.post("/phone-lines", json=SIP).json()
    assert (line["state"], line["has_secret"], line["max_calls"]) == ("ready", True, 2)
    assert "secret" not in line
    assert "pw" not in client.get("/phone-lines").text
    url = f"/phone-lines/{line['id']}"
    assert client.put(url, json={"name": "Desk", "fallback_destination": "800"}).json()["name"] == "Desk"
    assert client.put(url, json={"fallback_destination": None}).json()["fallback_destination"] is None
    assert client.put(url, json={"enabled": False}).json()["state"] == "off"
    assert client.post(f"{url}/reconnect").json()["state"] == "off"
    assert client.delete(url).status_code == 200
    assert client.get("/phone-lines").json() == []


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"secret": None}, "password"),
        ({"config": {"username": "601"}}, "server"),
        ({"kind": "threecx"}, "web address"),
        ({"inbound_agent_id": "nobody"}, "no longer exists"),
        ({"fallback_destination": "x@y"}, "dialled"),
    ],
)
def test_phone_line_mistakes_are_explained(client, change, problem):
    reply = client.post("/phone-lines", json={**SIP, **change})
    assert reply.status_code == 400
    assert problem in reply.json()["detail"]
    assert client.get("/phone-lines").json() == []


def test_password_is_not_sent_to_another_phone_system(client):
    line = client.post("/phone-lines", json=SIP).json()
    moved = {"config": {"server": "elsewhere.example.net", "username": "601"}}
    assert client.put(f"/phone-lines/{line['id']}", json=moved).status_code == 400
    assert client.put(f"/phone-lines/{line['id']}", json={**moved, "secret": "new"}).status_code == 200


def test_renaming_a_line_does_not_drop_its_calls(client):
    line = client.post("/phone-lines", json=SIP).json()
    driver = phone_lines._lines[line["id"]].driver
    client.put(f"/phone-lines/{line['id']}", json={"name": "Desk", "max_calls": 5})
    assert phone_lines._lines[line["id"]].driver is driver
    assert phone_lines._lines[line["id"]].max_calls == 5


def test_starting_a_support_agent_answers_the_line(client, db, monkeypatch):
    missing: list[str] = ["Whisper base"]

    async def missing_models(agent, db):
        return missing

    async def load_models(agent, db):
        pass

    monkeypatch.setattr(live_call, "missing_models", missing_models)
    monkeypatch.setattr(live_call, "load_models", load_models)
    line = client.post("/phone-lines", json=SIP).json()
    body = _agent_payload(name="Desk", mode="support", provider="line", phone_line_id=line["id"]).model_dump()
    agent = client.post("/agents", json=body).json()
    refused = client.post(f"/agents/{agent['id']}/start")
    assert refused.status_code == 400
    assert "Whisper base" in refused.json()["detail"]
    missing.clear()
    assert client.post(f"/agents/{agent['id']}/start").json()["status"] == "active"
    assert client.get("/phone-lines").json()[0]["inbound_agent_id"] == agent["id"]
    assert client.delete(f"/phone-lines/{line['id']}").status_code == 409
    client.delete(f"/agents/{agent['id']}")
    assert db.query(PhoneLine).one().inbound_agent_id is None


def test_an_agent_without_a_working_line_cannot_start(client):
    body = _agent_payload(provider="line").model_dump()
    agent = client.post("/agents", json=body).json()
    refused = client.post(f"/agents/{agent['id']}/start")
    assert refused.status_code == 400
    assert "phone line" in refused.json()["detail"]


def test_crm_connection_life_cycle(client, db):
    made = client.post("/crm-connections", json=CRM).json()
    assert (made["has_secret"], made["pending"]) == (True, 0)
    assert "key-1" not in client.get("/crm-connections").text
    url = f"/crm-connections/{made['id']}"
    assert client.post("/crm-connections", json=CRM).status_code == 400, "names are unique"
    assert client.put(url, json={"base_url": "http://crm.example.com"}).status_code == 400
    assert client.put(url, json={"base_url": "https://other.example.com"}).status_code == 400
    db.add(CrmDelivery(id="d", connection_id=made["id"], call_id="c", status="failed"))
    db.commit()
    assert client.get("/crm-connections").json()[0]["failed"] == 1
    assert client.post(f"{url}/retry").json() == {"queued": 1}
    agent = client.post("/agents", json=_agent_payload(crm_connection_id=made["id"]).model_dump()).json()
    assert client.delete(url).status_code == 409
    client.delete(f"/agents/{agent['id']}")
    assert client.delete(url).status_code == 200


def test_unknown_ids(client):
    assert client.post("/phone-lines/x/reconnect").status_code == 404
    assert client.post("/crm-connections/x/test").status_code == 404
    assert client.post("/agents/x/crm/sync").status_code == 404


def test_syncing_without_a_crm_says_so(client, db):
    agent = core.create_agent(_agent_payload(), db)
    reply = client.post(f"/agents/{agent.id}/crm/sync")
    assert reply.status_code == 502
    assert "no CRM connection" in reply.json()["detail"]
