"""The optional password for the whole API."""

from __future__ import annotations

import base64

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from backend.api_token import ApiTokenMiddleware

TOKEN = "correct horse"
UUID = "0f8fad5b-d9cb-469f-a165-70867728950e"


def make(token: str | None) -> TestClient:
    app = FastAPI()

    @app.api_route("/{path:path}", methods=["GET", "POST"])
    async def anything(path: str):
        return {"path": path}

    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        await socket.accept()
        await socket.send_text("in")

    app.add_middleware(ApiTokenMiddleware, token=token, allowed_origins=["http://localhost:5173"])
    return TestClient(app)


def basic(password: str) -> dict[str, str]:
    return {"Authorization": "Basic " + base64.b64encode(f"anyone:{password}".encode()).decode()}


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def test_nothing_changes_without_a_token():
    assert make("").get("/agents").status_code == 200


def test_everything_needs_the_token():
    client = make(TOKEN)
    for headers in ({}, bearer("wrong"), basic("wrong"), {"Authorization": "Basic !!"}, {"Authorization": TOKEN}):
        reply = client.get("/agents", headers=headers)
        assert reply.status_code == 401
        assert reply.headers["www-authenticate"].startswith("Basic")
    assert client.get("/agents", headers=bearer(TOKEN)).status_code == 200
    assert client.get("/agents", headers=basic(TOKEN)).status_code == 200


@pytest.mark.parametrize("path", ["/health", "/webhooks/twilio/voice", f"/calls/{UUID}/turns/{UUID}/audio"])
def test_open_paths(path):
    assert make(TOKEN).get(path).status_code == 200


@pytest.mark.parametrize("path", ["/healthz", "/calls", f"/calls/{UUID}", "/x/health", f"/calls/{UUID}/turns/x/audio"])
def test_lookalike_paths_are_not_open(path):
    assert make(TOKEN).get(path).status_code == 401


@pytest.mark.parametrize(
    ("headers", "allowed"),
    [
        ({}, True),
        ({"Origin": "http://testserver"}, True),
        ({"Origin": "http://localhost:5173"}, True),
        ({"Origin": "https://evil.example"}, False),
        ({"Origin": "null"}, False),
        ({"Sec-Fetch-Site": "cross-site"}, False),
    ],
)
def test_other_sites_cannot_use_a_remembered_password(headers, allowed):
    client = make(TOKEN)
    assert (client.post("/agents", headers={**basic(TOKEN), **headers}).status_code == 200) is allowed
    assert client.post("/agents", headers={**bearer(TOKEN), **headers}).status_code == 200


def test_websockets_need_it_too():
    client = make(TOKEN)
    with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws"):
        pass
    with client.websocket_connect("/ws", headers=bearer(TOKEN)) as socket:
        assert socket.receive_text() == "in"
