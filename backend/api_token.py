"""Optional password for the whole API.

Voicebox listens on localhost and trusts whoever can reach it. A server
that takes phone calls holds customers' names, numbers and transcripts and
can place calls, so anyone exposing it beyond their own machine should set
``VOICEBOX_API_TOKEN``. Programs send it as ``Authorization: Bearer …``;
browsers ask for it once as the password (any user name).
"""

from __future__ import annotations

import base64
import binascii
import json
import os
import re
import secrets
from urllib.parse import urlsplit

from starlette.types import ASGIApp, Receive, Scope, Send

# Checked some other way (Twilio signs its requests), needed before anyone
# can log in, or fetched by a phone system through an unguessable address.
_OPEN = re.compile(r"/health|/webhooks/twilio/.+|/calls/[0-9a-f-]{36}/turns/[0-9a-f-]{36}/audio")
_SAFE = {"GET", "HEAD", "OPTIONS"}


class ApiTokenMiddleware:
    """Pure ASGI, so event streams and WebSockets pass through untouched."""

    def __init__(self, app: ASGIApp, token: str | None = None, allowed_origins: list[str] | None = None) -> None:
        self.app = app
        self.token = (token if token is not None else os.environ.get("VOICEBOX_API_TOKEN", "")).strip()
        self.allowed_origins = set(allowed_origins or [])

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if not self.token or scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "GET")
        if method == "OPTIONS" or _OPEN.fullmatch(scope["path"]):
            await self.app(scope, receive, send)
            return
        headers = {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}
        kind, _, value = headers.get("authorization", "").partition(" ")
        given = value.strip()
        basic = kind.lower() == "basic"
        if basic:
            try:
                given = base64.b64decode(given, validate=True).decode().partition(":")[2]
            except (binascii.Error, UnicodeDecodeError):
                given = ""
        elif kind.lower() != "bearer":
            given = ""
        if not secrets.compare_digest(given.encode(), self.token.encode()):
            await self._refuse(scope, send, 401, "Enter the Voicebox API token.")
            return
        # Browsers attach a remembered password to requests other sites
        # trigger, so those must come from our own pages.
        unsafe = scope["type"] == "websocket" or method not in _SAFE
        if basic and unsafe and not self._same_site(headers):
            await self._refuse(scope, send, 403, "Cross-site request refused.")
            return
        await self.app(scope, receive, send)

    def _same_site(self, headers: dict[str, str]) -> bool:
        origin = headers.get("origin")
        if origin is None:
            return headers.get("sec-fetch-site", "none") in ("none", "same-origin")
        return origin in self.allowed_origins or urlsplit(origin).netloc.lower() == headers.get("host", "").lower()

    @staticmethod
    async def _refuse(scope: Scope, send: Send, status: int, detail: str) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008, "reason": detail})
            return
        body = json.dumps({"detail": detail}).encode()
        headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        if status == 401:
            headers.append((b"www-authenticate", b'Basic realm="Voicebox", charset="UTF-8"'))
        await send({"type": "http.response.start", "status": status, "headers": headers})
        await send({"type": "http.response.body", "body": body})
