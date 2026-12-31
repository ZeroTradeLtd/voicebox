"""3CX phone line, over the 3CX Call Control API (V20 and later).

3CX gives an "API integration" its own route point. This driver watches
that route point over a WebSocket, answers calls that reach it, places
calls from it, and exchanges the audio as raw 8 kHz PCM over two HTTP
streams per call. Protocol: https://www.3cx.com/docs/call-control-api/
and the behaviour of 3CX's own ``@3cx/call-control-sdk``.

Events only say *that* something changed, so every event leads to a fresh
read of that call's state.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import json
import logging
import re
import ssl
import time
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import quote, unquote, urlsplit

from .. import models
from .call_audio import FRAME_BYTES
from .phone_leg import CallLeg, DialError, IncomingCall

logger = logging.getLogger(__name__)

_UPSERT, _REMOVE = 0, 1
_RETRY_MAX_S = 60.0
_ANSWER_TIMEOUT_S = 10.0


class ThreeCXError(RuntimeError):
    def __init__(self, message: str, *, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


def validate(config: models.PhoneLineConfig) -> None:
    parts = urlsplit((config.pbx_url or "").strip())
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("Enter your 3CX web address, for example https://your-company.3cx.eu")
    if parts.scheme == "http":
        private = parts.hostname == "localhost"
        with contextlib.suppress(ValueError):
            private = private or ipaddress.ip_address(parts.hostname).is_private
        if not private:
            raise ValueError("The 3CX address must use https:// because the API key is sent to it.")
    if not (config.route_point or "").strip():
        raise ValueError("Enter the Client ID shown in 3CX under Integrations > API.")


class ThreeCXLeg(CallLeg):
    def __init__(self, line: ThreeCXLine, participant: int, *, number: str | None, name: str | None = None) -> None:
        super().__init__(number=number, name=name)
        self.line = line
        self.id = participant
        self.connected = asyncio.Event()
        self._tx: asyncio.Queue[bytes] = asyncio.Queue(maxsize=25)
        self._streams: list[asyncio.Task] = []

    def open_audio(self) -> None:
        if not self._streams:
            self._streams = [
                asyncio.create_task(self._keep(self._receive), name=f"3cx-in:{self.id}"),
                asyncio.create_task(self._keep(self._upload), name=f"3cx-out:{self.id}"),
            ]
            self.start_audio()

    def mark_closed(self, reason: str) -> None:
        super().mark_closed(reason)
        for task in self._streams:
            task.cancel()
        self.line.forget(self.id)

    async def _keep(self, stream: Callable[[], Awaitable[None]]) -> None:
        """3CX may end a stream while the call goes on; open it again."""
        delay = 0.25
        while not self.closed.is_set():
            opened = time.monotonic()
            try:
                await stream()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("3CX audio stream for call %s: %s", self.id, exc)
            delay = 0.25 if time.monotonic() - opened > 5 else min(delay * 2, 2.0)
            await asyncio.sleep(delay)

    async def _receive(self) -> None:
        async with self.line.listen(self.id) as chunks:
            async for chunk in chunks:
                self.feed(chunk)

    async def _upload(self) -> None:
        while not self._tx.empty():  # don't replay what piled up while reconnecting
            self._tx.get_nowait()
        await self.line.upload(self.id, self._tx)

    async def _send_frame(self, frame: bytes) -> None:
        if self._tx.full():
            self._tx.get_nowait()
        self._tx.put_nowait(frame[:FRAME_BYTES])

    async def _hang_up(self) -> None:
        await self.line.act(self.id, "drop")

    async def _transfer(self, destination: str) -> None:
        await self.line.act(self.id, "transferto", {"destination": destination})


class _Ringing(IncomingCall):
    def __init__(self, line: ThreeCXLine, state: dict[str, Any]) -> None:
        super().__init__(
            number=state.get("party_caller_id") or None,
            name=state.get("party_caller_name") or None,
            called=state.get("party_did") or None,
        )
        self.line = line
        self.id = int(state["id"])
        self.connected = asyncio.Event()
        if state.get("status") == "Connected":
            self.connected.set()

    async def answer(self) -> CallLeg:
        if not self.connected.is_set():
            await self.line.act(self.id, "answer")
            await asyncio.wait_for(self.connected.wait(), _ANSWER_TIMEOUT_S)
        leg = ThreeCXLeg(self.line, self.id, number=self.number, name=self.name)
        self.line.adopt(leg)
        leg.connected.set()
        leg.open_audio()
        return leg

    async def reject(self, destination: str | None = None) -> None:
        if self.gone.is_set():
            return
        if destination:
            action = "transferto" if self.connected.is_set() else "divert"
            await self.line.act(self.id, action, {"destination": destination})
        else:
            await self.line.act(self.id, "drop")


class ThreeCXLine:
    def __init__(
        self, config: models.PhoneLineConfig, secret: str, on_incoming: Callable[[IncomingCall], Awaitable[None]]
    ) -> None:
        self.base = (config.pbx_url or "").strip().rstrip("/")
        self.dn = (config.route_point or "").strip()
        self.state = "connecting"
        self.detail: str | None = None
        self._secret = secret
        self._on_incoming = on_incoming
        self._http: Any = None
        self._token = ""
        self._token_until = 0.0
        self._token_lock = asyncio.Lock()
        self._legs: dict[int, ThreeCXLeg] = {}
        self._ringing: dict[int, _Ringing] = {}
        # Calls seen while a dial request is in flight: they may be the call
        # we are placing, whose id we only learn from the response.
        self._dialing = 0
        self._unclaimed: dict[int, dict[str, Any]] = {}
        self._claimable = asyncio.Event()
        self._changed: set[int] = set()
        self._resync = False
        self._work = asyncio.Event()
        self._tasks: list[asyncio.Task] = []

    # ── Lifecycle ──────────────────────────────────────────────────────

    async def start(self) -> None:
        import httpx  # lazy

        self._http = httpx.AsyncClient(timeout=httpx.Timeout(15.0), limits=httpx.Limits(max_connections=None))
        self._tasks = [
            asyncio.create_task(self._watch(), name="3cx-events"),
            asyncio.create_task(self._refresh(), name="3cx-state"),
        ]

    async def stop(self) -> None:
        for leg in list(self._legs.values()):
            await leg.hangup()
        for task in self._tasks:
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._http is not None:
            await self._http.aclose()
        self.state = "off"

    async def _watch(self) -> None:
        import websockets  # lazy

        delay = 2.0
        while True:
            try:
                await self._bearer(rejected=self._token)
                await self._check_route_point()
                url = re.sub(r"^http", "ws", self.base) + "/callcontrol/ws"
                async with websockets.connect(
                    url,
                    additional_headers={"Authorization": f"Bearer {self._token}"},
                    ping_interval=10,
                    ping_timeout=15,
                    open_timeout=15,
                ) as ws:
                    self.state, self.detail, delay = "ready", None, 2.0
                    logger.info("3CX: connected to route point %s", self.dn)
                    self._resync = True
                    self._work.set()
                    last: int | None = None
                    async for message in ws:
                        last = self._on_event(message, last)
                raise ThreeCXError("3CX closed the connection.")
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.state = "error"
                self.detail = str(exc) if isinstance(exc, ThreeCXError) else f"Could not connect to 3CX: {exc}"
                logger.warning("3CX: %s Trying again in %.0f s.", self.detail, delay)
            await asyncio.sleep(delay)
            delay = min(delay * 2, _RETRY_MAX_S)

    async def _check_route_point(self) -> None:
        entries = await self._call("GET", "/callcontrol")
        for entry in entries if isinstance(entries, list) else []:
            if str(entry.get("dn", "")).lower() == self.dn.lower():
                self.dn = str(entry["dn"])
                if str(entry.get("type", "")).lower() == "wextension":
                    raise ThreeCXError(
                        f"'{self.dn}' is an ordinary 3CX extension, which can't carry an agent's audio. "
                        "Use the Client ID of the API integration."
                    )
                return
        raise ThreeCXError(f"3CX accepted the key but it has no access to '{self.dn}'. Check the Client ID.")

    # ── Events and state ───────────────────────────────────────────────

    def _on_event(self, message: str | bytes, last: int | None) -> int | None:
        try:
            data = json.loads(message)
            sequence = data.get("sequence")
            event = data.get("event") or {}
            kind, entity = event.get("event_type"), str(event.get("entity") or "")
        except (ValueError, AttributeError):
            return last
        if isinstance(sequence, int):
            if last is not None and sequence != last + 1:
                self._resync = True  # something was missed
                self._work.set()
            last = sequence
        match = re.fullmatch(r"/callcontrol/([^/]+)/participants/(\d+)", entity)
        if match and unquote(match[1]).lower() == self.dn.lower():
            participant = int(match[2])
            if kind == _REMOVE:
                self._changed.discard(participant)
                self._gone(participant)
            elif kind == _UPSERT:
                self._changed.add(participant)
                self._work.set()
        return last

    async def _refresh(self) -> None:
        """Re-read whatever changed, one request at a time so an old answer
        can never overwrite a newer one."""
        while True:
            await self._work.wait()
            self._work.clear()
            if self._resync:
                self._resync = False
                try:
                    current = await self._call("GET", f"{self._path}/participants")
                except Exception as exc:
                    logger.warning("3CX: could not read current calls: %s", exc)
                    await asyncio.sleep(1)
                    self._resync = True
                    self._work.set()
                    continue
                current = [p for p in current or [] if isinstance(p, dict) and p.get("id") is not None]
                present = {int(p["id"]) for p in current}
                for known in [*self._legs, *self._ringing, *self._unclaimed]:
                    if known not in present:
                        self._gone(known)
                for state in current:
                    await self._apply(state)
            while self._changed:
                participant = self._changed.pop()
                try:
                    await self._apply(await self._call("GET", f"{self._path}/participants/{participant}"))
                except ThreeCXError as exc:
                    if exc.code == 404:
                        self._gone(participant)
                    else:
                        logger.warning("3CX: could not read call %s: %s", participant, exc)

    async def _apply(self, state: dict[str, Any] | None) -> None:
        if not isinstance(state, dict) or state.get("id") is None:
            return
        participant, status = int(state["id"]), state.get("status")
        known = self._legs.get(participant) or self._ringing.get(participant)
        if known is not None:
            if status == "Connected":
                known.connected.set()
            return
        if self._dialing:
            self._unclaimed[participant] = state
            self._claimable.set()
            return
        if status in ("Ringing", "Connected"):
            self._ringing[participant] = ringing = _Ringing(self, state)
            await self._on_incoming(ringing)

    def _gone(self, participant: int) -> None:
        self._unclaimed.pop(participant, None)
        ringing = self._ringing.pop(participant, None)
        if ringing is not None:
            ringing.gone.set()
        leg = self._legs.get(participant)
        if leg is not None:
            leg.mark_closed("the other side hung up")

    def adopt(self, leg: ThreeCXLeg) -> None:
        self._ringing.pop(leg.id, None)
        self._legs[leg.id] = leg

    def forget(self, participant: int) -> None:
        self._legs.pop(participant, None)

    # ── Dialling ───────────────────────────────────────────────────────

    async def dial(self, destination: str, *, timeout: float) -> CallLeg:
        self._dialing += 1
        try:
            leg = await self._make_call(destination, timeout)
        finally:
            self._dialing -= 1
            if not self._dialing:
                # Whatever is left wasn't ours: someone was calling in.
                left, self._unclaimed = self._unclaimed, {}
                self._changed.update(left)
                self._work.set()
        waits = [asyncio.create_task(leg.connected.wait()), asyncio.create_task(leg.closed.wait())]
        try:
            await asyncio.wait(waits, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        except asyncio.CancelledError:
            await asyncio.shield(leg.hangup())
            raise
        finally:
            for wait in waits:
                wait.cancel()
        if leg.closed.is_set():
            raise DialError("They didn't pick up, or the line was busy.")
        if not leg.connected.is_set():
            await leg.hangup()
            raise DialError(f"No answer after {timeout:.0f} seconds.")
        leg.open_audio()
        return leg

    async def _make_call(self, destination: str, timeout: float) -> ThreeCXLeg:
        try:
            answer = await self._call(
                "POST",
                f"{self._path}/makecall",
                json={"destination": destination, "timeout": int(timeout)},
                timeout=timeout + 15,
            )
        except ThreeCXError as exc:
            raise DialError(f"3CX could not place the call: {exc}", outcome="error") from exc
        answer = answer if isinstance(answer, dict) else {}
        if str(answer.get("finalstatus") or "Success").lower() in ("rejected", "failed"):
            why = answer.get("reasontext") or answer.get("reason") or "no reason given"
            busy = re.search(r"busy|no.?answer|declin|timeout", str(why), re.IGNORECASE)
            raise DialError(f"3CX could not place the call: {why}", outcome="no_answer" if busy else "error")
        result = answer.get("result")
        state = result if isinstance(result, dict) and result.get("id") is not None else await self._claim(destination)
        leg = ThreeCXLeg(self, int(state["id"]), number=destination)
        state = self._unclaimed.pop(leg.id, state)
        self._legs[leg.id] = leg
        if state.get("status") == "Connected":
            leg.connected.set()
        else:
            self._changed.add(leg.id)  # it may have been answered in between
            self._work.set()
        return leg

    async def _claim(self, destination: str) -> dict[str, Any]:
        """3CX accepted the call without saying which one it is: recognise it
        by the number, or by being the only one we could be dialling."""
        digits = re.sub(r"\D", "", destination)[-9:]
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            for participant, state in list(self._unclaimed.items()):
                party = re.sub(r"\D", "", str(state.get("party_caller_id") or state.get("party_dn") or ""))
                if (digits and party.endswith(digits)) or state.get("status") == "Dialing":
                    return self._unclaimed.pop(participant)
            self._claimable.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._claimable.wait(), 1)
        raise DialError("3CX accepted the call but never reported it.", outcome="error")

    # ── HTTP ───────────────────────────────────────────────────────────

    @property
    def _path(self) -> str:
        return f"/callcontrol/{quote(self.dn, safe='')}"

    async def _bearer(self, *, rejected: str | None = None) -> str:
        """A valid token; a new one if 3CX just ``rejected`` the current one."""
        async with self._token_lock:
            if self._token == rejected or time.monotonic() >= self._token_until:
                resp = await self._http.post(
                    f"{self.base}/connect/token",
                    data={"client_id": self.dn, "client_secret": self._secret, "grant_type": "client_credentials"},
                )
                if resp.status_code in (400, 401, 403):
                    raise ThreeCXError("3CX rejected the Client ID or API key.", code=resp.status_code)
                if resp.status_code != 200:
                    raise ThreeCXError(f"3CX sign-in failed ({resp.status_code}).", code=resp.status_code)
                body = resp.json()
                self._token = str(body["access_token"])
                self._token_until = time.monotonic() + max(30.0, float(body.get("expires_in") or 60) - 60)
            return self._token

    async def _call(self, method: str, path: str, *, timeout: float = 15.0, **kwargs: Any) -> Any:
        token: str | None = None
        for _ in range(2):
            token = await self._bearer(rejected=token)
            resp = await self._http.request(
                method, self.base + path, headers={"Authorization": f"Bearer {token}"}, timeout=timeout, **kwargs
            )
            if resp.status_code != 401:
                break
        if resp.status_code >= 300:
            raise ThreeCXError(self._explain(resp), code=resp.status_code)
        if not resp.content:
            return None
        try:
            return resp.json()
        except ValueError:
            return None

    @staticmethod
    def _explain(resp: Any) -> str:
        said = ""
        with contextlib.suppress(Exception):
            body = resp.json()
            said = str(body.get("reasontext") or body.get("detail") or body.get("title") or body.get("error") or "")
        known = {
            401: "3CX no longer accepts the API key.",
            403: "3CX refused: the integration may lack Call Control access, or the licence doesn't include it.",
            404: "3CX no longer has this call.",
            422: "3CX says this isn't possible for the call right now.",
            424: "The phone system rejected the request.",
        }.get(resp.status_code, f"3CX answered {resp.status_code}.")
        return f"{known} ({said[:200]})" if said else known

    async def act(self, participant: int, action: str, body: dict[str, Any] | None = None) -> None:
        await self._call("POST", f"{self._path}/participants/{participant}/{action}", json=body or {})

    @contextlib.asynccontextmanager
    async def listen(self, participant: int):
        """What the caller says, as raw chunks."""
        import httpx  # lazy

        token = await self._bearer()
        async with self._http.stream(
            "GET",
            f"{self.base}{self._path}/participants/{participant}/stream",
            headers={"Authorization": f"Bearer {token}"},
            timeout=httpx.Timeout(10.0, read=None),
        ) as resp:
            if resp.status_code == 401:
                await self._bearer(rejected=token)
            if resp.status_code >= 300:
                raise ThreeCXError(f"3CX refused the audio stream ({resp.status_code}).", code=resp.status_code)
            yield resp.aiter_raw()

    async def upload(self, participant: int, frames: asyncio.Queue[bytes]) -> None:
        """Send frames as one endless request until 3CX ends it. Done on the
        bare socket because HTTP clients only look for the answer after the
        whole body is sent, and this body never finishes."""
        token = await self._bearer()
        parts = urlsplit(self.base)
        tls = parts.scheme == "https"
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(
                parts.hostname,
                parts.port or (443 if tls else 80),
                ssl=ssl.create_default_context() if tls else None,
            ),
            10,
        )
        answer = asyncio.create_task(reader.readline())
        try:
            writer.write(
                f"POST {parts.path}{self._path}/participants/{participant}/stream HTTP/1.1\r\n"
                f"Host: {parts.netloc}\r\nAuthorization: Bearer {token}\r\n"
                "Content-Type: application/octet-stream\r\nTransfer-Encoding: chunked\r\n\r\n".encode()
            )
            while not answer.done():
                frame = await frames.get()
                writer.write(b"%x\r\n%b\r\n" % (len(frame), frame))
                await writer.drain()
            status = re.match(rb"HTTP/1\.[01] (\d{3})", await answer)
            code = int(status[1]) if status else 0
            if code == 401:
                await self._bearer(rejected=token)
            if code >= 300:
                raise ThreeCXError(f"3CX refused our audio ({code}).", code=code)
        finally:
            answer.cancel()
            writer.transport.abort()
