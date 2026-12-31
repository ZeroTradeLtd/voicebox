"""A stand-in for the 3CX Call Control API, faithful to its documentation
and to how 3CX's own SDK drives it. Real HTTP and WebSocket on a local port.

Quirks kept on purpose, because the driver must cope with them: events only
name what changed, ``makecall`` can answer 202 without saying which call it
created, tokens expire, and audio streams may be cut while a call goes on.
"""

from __future__ import annotations

import asyncio
import contextlib

import numpy as np
import uvicorn
from fastapi import FastAPI, Request, WebSocket
from fastapi.responses import JSONResponse, StreamingResponse

KEY = "api-key-1"
DN = "voicebot"


def tone(hz: float, seconds: float) -> bytes:
    t = np.arange(int(8000 * seconds))
    return (np.sin(2 * np.pi * hz * t / 8000) * 8000).astype("<i2").tobytes()


def pitch(pcm: bytes) -> int:
    x = np.frombuffer(pcm, dtype="<i2").astype(float)
    return round(int(np.argmax(np.abs(np.fft.rfft(x * np.hanning(len(x)))))) * 8000 / len(x)) if len(x) > 800 else 0


class Fake3CX:
    def __init__(self) -> None:
        self.calls: dict[int, dict] = {}
        self.heard: dict[int, bytearray] = {}
        self.actions: list[tuple] = []
        self.uploads: dict[int, int] = {}
        self.sockets: set[WebSocket] = set()
        self.sequence = 0
        self.next_id = 100
        self.tokens: set[str] = set()
        self.issued = 0
        self.accepted_without_id = False  # makecall answers 202
        self.on_dial = "answer"  # answer | ignore | busy | reject
        self.cut_upload_after: int | None = None  # bytes; then 3CX ends the upload once
        self.dn_type = "Wroutepoint"
        self.app = self._build()
        self.url = ""

    # What a phone network does

    async def ring(self, number: str = "+447700900123", name: str = "Jane Caller", did: str = "442071234567") -> int:
        pid = self._add(status="Ringing", party_caller_id=number, party_caller_name=name, party_did=did)
        await self.push(0, pid)
        return pid

    async def hang_up(self, pid: int) -> None:
        self.calls.pop(pid, None)
        await self.push(1, pid)

    async def connect(self, pid: int) -> None:
        self.calls[pid]["status"] = "Connected"
        await self.push(0, pid)

    async def push(self, kind: int, pid: int, *, skip: int = 0) -> None:
        self.sequence += 1 + skip
        event = {"event_type": kind, "entity": f"/callcontrol/{DN}/participants/{pid}", "attached_data": None}
        for ws in list(self.sockets):
            with contextlib.suppress(Exception):
                await ws.send_json({"sequence": self.sequence, "event": event})

    def _add(self, **state) -> int:
        self.next_id += 1
        self.calls[self.next_id] = {"id": self.next_id, "dn": DN, "callid": self.next_id, "legid": 1, **state}
        self.heard[self.next_id] = bytearray()
        return self.next_id

    # The API

    def _build(self) -> FastAPI:
        app = FastAPI()

        def allowed(request) -> bool:
            return request.headers.get("authorization", "").removeprefix("Bearer ") in self.tokens

        denied = JSONResponse({"error": "unauthorized"}, 401)

        @app.post("/connect/token")
        async def token(request: Request):
            form = await request.form()
            if form.get("client_id") != DN or form.get("client_secret") != KEY:
                return JSONResponse({"error": "invalid_client"}, 400)
            assert form.get("grant_type") == "client_credentials"
            self.issued += 1
            self.tokens = {f"token-{self.issued}"}
            return {"access_token": f"token-{self.issued}", "token_type": "Bearer", "expires_in": 3600}

        @app.get("/callcontrol")
        async def everything(request: Request):
            if not allowed(request):
                return denied
            return [{"dn": DN, "type": self.dn_type, "devices": [], "participants": list(self.calls.values())}]

        @app.get("/callcontrol/{dn}/participants")
        async def participants(dn: str, request: Request):
            return list(self.calls.values()) if allowed(request) else denied

        @app.get("/callcontrol/{dn}/participants/{pid}")
        async def participant(dn: str, pid: int, request: Request):
            if not allowed(request):
                return denied
            return self.calls.get(pid) or JSONResponse({"detail": "gone"}, 404)

        @app.post("/callcontrol/{dn}/makecall")
        async def makecall(dn: str, request: Request):
            if not allowed(request):
                return denied
            body = await request.json()
            self.actions.append(("makecall", body["destination"]))
            if self.on_dial == "reject":
                return {"finalstatus": "Failed", "reasontext": "Destination is not reachable", "result": None}
            pid = self._add(status="Dialing", party_caller_id=body["destination"])
            state = dict(self.calls[pid])
            await self.push(0, pid)

            async def network() -> None:
                await asyncio.sleep(0.1)
                if self.on_dial == "answer":
                    await self.connect(pid)
                elif self.on_dial == "busy":
                    await self.hang_up(pid)

            self._network = asyncio.create_task(network())
            if self.accepted_without_id:
                return JSONResponse({"finalstatus": "Success"}, 202)
            return {"finalstatus": "Success", "result": state}

        @app.post("/callcontrol/{dn}/participants/{pid}/stream")
        async def upload(dn: str, pid: int, request: Request):
            if not allowed(request):
                return denied
            if pid not in self.calls:
                return JSONResponse({}, 404)
            assert request.headers["content-type"] == "application/octet-stream"
            self.uploads[pid] = self.uploads.get(pid, 0) + 1
            got = 0
            async for chunk in request.stream():
                if pid not in self.calls:
                    break
                self.heard[pid] += chunk
                got += len(chunk)
                if self.cut_upload_after and self.uploads[pid] == 1 and got >= self.cut_upload_after:
                    break
            return JSONResponse({}, 202)

        @app.get("/callcontrol/{dn}/participants/{pid}/stream")
        async def download(dn: str, pid: int, request: Request):
            if not allowed(request):
                return denied

            async def audio():
                sound, i = tone(440, 1), 0
                while pid in self.calls:
                    # Odd-sized chunks: the network does not respect frames.
                    yield (sound + sound)[i : i + 334]
                    i = (i + 334) % len(sound)
                    await asyncio.sleep(334 / 16000)

            return StreamingResponse(audio(), media_type="application/octet-stream")

        @app.post("/callcontrol/{dn}/participants/{pid}/{action}")
        async def act(dn: str, pid: int, action: str, request: Request):
            if not allowed(request):
                return denied
            body = await request.json()
            self.actions.append((action, pid, body.get("destination")))
            if pid not in self.calls:
                return JSONResponse({}, 404)
            if action == "answer":
                await self.connect(pid)
            elif action == "transferto" and body.get("destination") == "999":
                return JSONResponse({"reasontext": "No such extension"}, 424)
            else:
                await self.hang_up(pid)
            return {"finalstatus": "Success", "result": self.calls.get(pid)}

        @app.websocket("/callcontrol/ws")
        async def events(ws: WebSocket):
            if not allowed(ws):
                await ws.close(1008)
                return
            await ws.accept()
            self.sockets.add(ws)
            try:
                while True:
                    await ws.receive_text()
            except Exception:
                self.sockets.discard(ws)

        return app

    @contextlib.asynccontextmanager
    async def running(self):
        server = uvicorn.Server(uvicorn.Config(self.app, host="127.0.0.1", port=0, log_level="error", ws="websockets"))
        task = asyncio.create_task(server.serve())
        while not server.started:
            await asyncio.sleep(0.01)
        self.url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
        try:
            yield self
        finally:
            self.calls.clear()
            server.should_exit = server.force_exit = True
            await task
