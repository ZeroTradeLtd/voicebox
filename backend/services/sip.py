"""SIP phone line: a small SIP extension for any PBX or trunk that speaks it.

Covers what an agent on a phone needs and nothing more: registering with a
password, taking and placing calls, answering hold and media changes, blind
transfer, and G.711 audio. It works as an ordinary extension on FreeSWITCH,
Asterisk/FreePBX, 3CX and most SIP trunks.

Limits, on purpose: UDP and IPv4 only, and the audio is not encrypted. Run
it on the same private network (or VPN) as the phone system. Packets from
any address other than the configured phone system are ignored.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import ipaddress
import logging
import random
import re
import secrets
import socket
import struct
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from functools import partial
from urllib.parse import quote, unquote

from .. import models
from .call_audio import alaw_to_pcm, pcm_to_alaw, pcm_to_ulaw, ulaw_to_pcm
from .phone_leg import CallLeg, DialError, IncomingCall

logger = logging.getLogger(__name__)

Address = tuple[str, int]

T1, T2 = 0.5, 4.0  # RFC 3261 retransmission timers
_LINGER_S = 32.0
_REPLY_TIMEOUT_S = 10.0
_REGISTER_EXPIRES_S = 300
_KEEPALIVE_S = 20.0
_RETRY_MAX_S = 60.0
_TRANSFER_TIMEOUT_S = 25.0
# A dead phone system never says goodbye; its audio just stops.
_AUDIO_LOST_S = 60.0

_USER_AGENT = "voicebox"
_ALLOW = "INVITE, ACK, CANCEL, BYE, OPTIONS, UPDATE, INFO, NOTIFY"
_COMPACT = {
    "i": "call-id",
    "f": "from",
    "t": "to",
    "v": "via",
    "m": "contact",
    "c": "content-type",
    "l": "content-length",
}
_PCMU, _PCMA, _DTMF = 0, 8, 101
_ENCODE = {_PCMU: pcm_to_ulaw, _PCMA: pcm_to_alaw}
_DECODE = {_PCMU: ulaw_to_pcm, _PCMA: alaw_to_pcm}
# Nobody there right now, as opposed to something being wrong.
_NOT_NOW = {408, 480, 486, 487, 600, 603}


class SipError(RuntimeError):
    pass


def validate(config: models.PhoneLineConfig) -> None:
    server = (config.server or "").strip()
    if not re.fullmatch(r"[A-Za-z0-9.-]{1,255}", server):
        raise ValueError("Enter the SIP server's host name or IPv4 address, without sip: or a port.")
    if config.domain and not re.fullmatch(r"[A-Za-z0-9.-]{1,255}", config.domain.strip()):
        raise ValueError("The SIP domain is not a valid host name.")
    for value in (config.username, config.auth_username):
        if value and re.search(r"[\s\"<>@;\\]", value):
            raise ValueError("SIP user names can't contain spaces, quotes or @.")
    if not (config.username or "").strip():
        raise ValueError("Enter the extension or SIP user name.")
    for address in [*config.allowed_addresses, *([config.public_address] if config.public_address else [])]:
        try:
            ipaddress.IPv4Address(address)
        except ValueError as exc:
            raise ValueError(f"'{address}' is not an IPv4 address.") from exc
    if (config.rtp_port_min or config.rtp_port_max) and config.rtp_port_max < config.rtp_port_min + 2:
        raise ValueError("The audio port range must start low, end high and hold at least two ports.")


# ── Messages ───────────────────────────────────────────────────────────


def _split_commas(value: str) -> list[str]:
    """Split a header list on commas that aren't inside quotes or <>."""
    parts, depth, quoted, start = [], 0, False, 0
    for i, ch in enumerate(value):
        if ch == '"' and value[i - 1 : i] != "\\":
            quoted = not quoted
        elif not quoted and ch == "<":
            depth += 1
        elif not quoted and ch == ">":
            depth -= 1
        elif not quoted and depth == 0 and ch == ",":
            parts.append(value[start:i].strip())
            start = i + 1
    return [p for p in [*parts, value[start:].strip()] if p]


@dataclass
class Message:
    start: str
    headers: list[tuple[str, str]] = field(default_factory=list)
    body: bytes = b""

    @classmethod
    def parse(cls, data: bytes) -> Message | None:
        head, _, body = data.partition(b"\r\n\r\n")
        lines = re.sub(r"\r\n[ \t]+", " ", head.decode("utf-8", "replace")).split("\r\n")
        if not re.fullmatch(r"SIP/2\.0 \d{3}.*|[A-Z]+ \S+ SIP/2\.0", lines[0]):
            return None
        message = cls(lines[0])
        for line in lines[1:]:
            name, colon, value = line.partition(":")
            if colon:
                name = name.strip().lower()
                message.headers.append((_COMPACT.get(name, name), value.strip()))
        length = message.get("content-length")
        message.body = body[: int(length)] if length.isdigit() else body
        needed = ("via", "from", "to", "call-id", "cseq")
        return message if all(message.get(name) for name in needed) else None

    def encode(self) -> bytes:
        lines = [self.start, *(f"{name}: {value}" for name, value in self.headers)]
        lines.append(f"Content-Length: {len(self.body)}")
        return ("\r\n".join(lines) + "\r\n\r\n").encode() + self.body

    def get(self, name: str) -> str:
        return next((v for n, v in self.headers if n.lower() == name), "")

    def get_all(self, name: str) -> list[str]:
        return [part for n, v in self.headers if n.lower() == name for part in _split_commas(v)]

    @property
    def status(self) -> int:
        return int(self.start[8:11]) if self.start.startswith("SIP/2.0 ") else 0

    @property
    def reason(self) -> str:
        return self.start[12:].strip()

    @property
    def method(self) -> str:
        """The request's method, or for a response the one it answers."""
        return self.get("cseq").split()[-1].upper() if self.status else self.start.split()[0]

    @property
    def cseq(self) -> int:
        number = self.get("cseq").split()[0]
        return int(number) if number.isdigit() else 0

    @property
    def branch(self) -> str:
        return _param(self.get_all("via")[0], "branch")


def _param(header: str, name: str) -> str:
    match = re.search(rf";\s*{name}\s*=\s*\"?([^;,\s\">]+)", re.sub(r"<[^>]*>", "", header), re.IGNORECASE)
    return match[1] if match else ""


def _uri(header: str) -> str:
    match = re.search(r"<([^>]+)>", header)
    return match[1] if match else header.split(";")[0].strip()


def _user(header: str) -> str:
    match = re.match(r"(?:sips?|tel):([^@;>]+)", _uri(header), re.IGNORECASE)
    return unquote(match[1]) if match else ""


def _display_name(header: str) -> str | None:
    match = re.match(r'\s*(?:"((?:[^"\\]|\\.)*)"|([^<"]*?))\s*<', header)
    name = (match[1] or match[2] or "").replace("\\", "").strip() if match else ""
    return name or None


def digest(
    challenge: str, *, method: str, uri: str, username: str, password: str, count: int = 1, cnonce: str | None = None
) -> str | None:
    """The Authorization value for a digest challenge, or None if the server
    wants an algorithm we don't have."""
    if not challenge.lower().startswith("digest"):
        return None
    given = {k.lower(): v.strip('"') for k, v in re.findall(r'(\w+)\s*=\s*("[^"]*"|[^\s,]+)', challenge[6:])}
    algorithm = given.get("algorithm", "MD5")
    hashes = {"MD5": hashlib.md5, "SHA-256": hashlib.sha256}
    if algorithm.upper() not in hashes:
        return None

    def h(text: str) -> str:
        return hashes[algorithm.upper()](text.encode()).hexdigest()

    realm, nonce = given.get("realm", ""), given.get("nonce", "")
    ha1, ha2 = h(f"{username}:{realm}:{password}"), h(f"{method}:{uri}")
    out = f'Digest username="{username}", realm="{realm}", nonce="{nonce}", uri="{uri}", algorithm={algorithm}'
    if "auth" in [q.strip() for q in given.get("qop", "").split(",")]:
        cnonce = cnonce or secrets.token_hex(8)
        out += f', response="{h(f"{ha1}:{nonce}:{count:08x}:{cnonce}:auth:{ha2}")}"'
        out += f', qop=auth, nc={count:08x}, cnonce="{cnonce}"'
    else:
        out += f', response="{h(f"{ha1}:{nonce}:{ha2}")}"'
    return out + (f', opaque="{given["opaque"]}"' if "opaque" in given else "")


# ── Audio description (SDP) ────────────────────────────────────────────


@dataclass
class Media:
    address: Address
    codec: int
    direction: str = "sendrecv"


def parse_sdp(body: bytes) -> Media | None:
    """Where and how the other side wants audio, or None if it offers
    nothing we can speak."""
    session_ip, ip, port, codecs, direction, in_audio = "", "", 0, [], "sendrecv", False
    for line in body.decode("utf-8", "replace").splitlines():
        kind, _, value = line.partition("=")
        if kind == "m":
            fields = value.split()
            if codecs or len(fields) < 4:
                in_audio = False
                continue
            in_audio = fields[0] == "audio" and fields[2] == "RTP/AVP"
            if in_audio:
                port = int(fields[1].split("/")[0])
                codecs = [int(c) for c in fields[3:] if c.isdigit()]
        elif kind == "c" and value.startswith("IN IP4 "):
            if in_audio:
                ip = value.split()[2].split("/")[0]
            elif not session_ip:
                session_ip = value.split()[2].split("/")[0]
        elif kind == "a" and value in ("sendrecv", "sendonly", "recvonly", "inactive") and (in_audio or not codecs):
            direction = value
    codec = next((c for c in codecs if c in _ENCODE), None)
    address = ip or session_ip
    try:
        ipaddress.IPv4Address(address)
    except ValueError:
        return None
    if codec is None or not port:
        return None
    return Media((address, port), codec, "inactive" if address == "0.0.0.0" else direction)


def build_sdp(ip: str, port: int, *, session: int, version: int, codec: int | None = None, theirs: str = "") -> bytes:
    """Our side: an offer of both G.711 kinds, or an answer with ``codec``."""
    codecs = [codec] if codec is not None else [_PCMA, _PCMU]
    names = {_PCMU: "PCMU", _PCMA: "PCMA"}
    ours = {"sendonly": "recvonly", "recvonly": "sendonly", "inactive": "inactive"}.get(theirs, "sendrecv")
    lines = [
        "v=0",
        f"o=voicebox {session} {version} IN IP4 {ip}",
        "s=voicebox",
        f"c=IN IP4 {ip}",
        "t=0 0",
        f"m=audio {port} RTP/AVP {' '.join(map(str, codecs))} {_DTMF}",
        *(f"a=rtpmap:{c} {names[c]}/8000" for c in codecs),
        f"a=rtpmap:{_DTMF} telephone-event/8000",
        f"a=fmtp:{_DTMF} 0-16",
        "a=ptime:20",
        f"a={ours}",
    ]
    return ("\r\n".join(lines) + "\r\n").encode()


# ── One call ───────────────────────────────────────────────────────────


class _Rtp(asyncio.DatagramProtocol):
    def __init__(self, leg: SipLeg) -> None:
        self.leg = leg

    def datagram_received(self, data: bytes, addr: Address) -> None:
        self.leg.on_rtp(data, addr)


class SipLeg(CallLeg):
    """A call and its SIP dialog."""

    def __init__(self, line: SipLine, call_id: str, *, number: str | None, name: str | None = None) -> None:
        super().__init__(number=number, name=name)
        self.line = line
        self.call_id = call_id
        self.local_tag = secrets.token_hex(6)
        self.remote_tag = ""
        self.local = ""  # From/To as we appear in this dialog, without tag
        self.remote = ""
        self.target = ""
        self.routes: list[str] = []
        self.cseq = random.randint(1, 5000)
        self.remote_cseq = 0
        self.acked = asyncio.Event()
        self.media: Media | None = None
        self.rtp_port = 0
        self._sdp_session = random.randint(1, 2**31)
        self._sdp_version = 1
        self._rtp: asyncio.DatagramTransport | None = None
        self._send_to: Address | None = None
        self._seq = random.randint(0, 0xFFFF)
        self._stamp = random.randint(0, 0xFFFFFFFF)
        self._ssrc = random.randint(0, 0xFFFFFFFF)
        self._first = True
        self._last_seq: int | None = None
        self._last_rtp = 0.0
        self._transferring: asyncio.Future[None] | None = None
        self._ending: asyncio.Task | None = None

    # Audio

    async def open_rtp(self) -> None:
        loop = asyncio.get_running_loop()
        self._rtp, self.rtp_port = await self.line.open_rtp_socket(lambda: _Rtp(self))
        self._last_rtp = loop.time()

    def describe(self, *, answer: bool = False) -> bytes:
        sdp = build_sdp(
            self.line.address[0],
            self.rtp_port,
            session=self._sdp_session,
            version=self._sdp_version,
            codec=self.media.codec if answer and self.media else None,
            theirs=self.media.direction if answer and self.media else "",
        )
        self._sdp_version += 1
        return sdp

    def set_media(self, media: Media) -> None:
        if self.media is None or media.address != self.media.address:
            self._send_to = media.address
        self.media = media
        self._last_rtp = asyncio.get_running_loop().time()

    def on_rtp(self, data: bytes, addr: Address) -> None:
        if len(data) < 12 or data[0] >> 6 != 2 or self.media is None:
            return
        # The advertised address, or the phone system itself (behind NAT the
        # two differ). Anyone else could be talking into someone's call.
        if addr[0] != self.media.address[0] and not self.line.trusts(addr[0]):
            return
        self._send_to = addr
        self._last_rtp = asyncio.get_running_loop().time()
        kind = data[1] & 0x7F
        seq = struct.unpack_from("!H", data, 2)[0]
        if self._last_seq is not None and (self._last_seq - seq) & 0xFFFF < 0x4000:
            return  # late or duplicate
        self._last_seq = seq
        if kind not in _DECODE:
            return  # key presses, comfort noise
        start = 12 + 4 * (data[0] & 0x0F)
        if data[0] & 0x10 and len(data) >= start + 4:
            start += 4 + 4 * struct.unpack_from("!H", data, start + 2)[0]
        end = len(data) - (data[-1] if data[0] & 0x20 else 0)
        if start < end:
            self.feed(_DECODE[kind](data[start:end]))

    async def _send_frame(self, frame: bytes) -> None:
        if self.media is None or self._rtp is None or self._send_to is None:
            return
        held = self.media.direction in ("sendonly", "inactive")
        silent_for = asyncio.get_running_loop().time() - self._last_rtp
        if not held and silent_for > _AUDIO_LOST_S and self._ending is None:
            logger.warning("SIP: no audio for %.0f s, ending the call", silent_for)
            self._ending = asyncio.create_task(self.hangup())
        self._seq = (self._seq + 1) & 0xFFFF
        self._stamp = (self._stamp + len(frame) // 2) & 0xFFFFFFFF
        if held:
            return
        marker = 0x80 if self._first else 0
        self._first = False
        header = struct.pack("!BBHII", 0x80, marker | self.media.codec, self._seq, self._stamp, self._ssrc)
        self._rtp.sendto(header + _ENCODE[self.media.codec](frame), self._send_to)

    # Signalling

    def request(self, method: str, *, extra: list[tuple[str, str]] | None = None, cseq: int | None = None) -> Message:
        """A request inside this call's dialog."""
        if cseq is None:
            self.cseq += 1
            cseq = self.cseq
        to = f"{self.remote};tag={self.remote_tag}" if self.remote_tag else self.remote
        return Message(
            f"{method} {self.target} SIP/2.0",
            [
                ("Max-Forwards", "70"),
                *(("Route", r) for r in self.routes),
                ("From", f"{self.local};tag={self.local_tag}"),
                ("To", to),
                ("Call-ID", self.call_id),
                ("CSeq", f"{cseq} {method}"),
                ("Contact", self.line.contact),
                ("User-Agent", _USER_AGENT),
                *(extra or []),
            ],
        )

    def mark_closed(self, reason: str) -> None:
        if self._transferring is not None and not self._transferring.done():
            self._transferring.set_result(None)  # they left because the transfer went through
            reason = "transferred"
        super().mark_closed(reason)
        self.line.forget(self)
        if self._rtp is not None:
            self._rtp.close()
            self._rtp = None

    async def _hang_up(self) -> None:
        if not self.acked.is_set():  # a BYE may not overtake the ACK of our 200
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self.acked.wait(), 2)
        with contextlib.suppress(SipError):
            await self.line.send_authorized(lambda: self.request("BYE"))

    async def _transfer(self, destination: str) -> None:
        self._transferring = asyncio.get_running_loop().create_future()
        refer_to = f"<{self.line.uri_for(destination)}>"
        extra = [("Refer-To", refer_to), ("Referred-By", self.line.identity)]
        try:
            reply = await self.line.send_authorized(lambda: self.request("REFER", extra=extra))
            if not 200 <= reply.status < 300:
                raise SipError(f"The phone system refused the transfer ({reply.status} {reply.reason}).")
            # Some systems accept and say nothing more; then hang up our side.
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(asyncio.shield(self._transferring), _TRANSFER_TIMEOUT_S)
        finally:
            waiting, self._transferring = self._transferring, None
            if waiting.done() and not waiting.cancelled():
                waiting.exception()
        if not self.closed.is_set():
            await self._hang_up()

    def on_transfer_progress(self, body: bytes) -> None:
        match = re.match(rb"SIP/2\.0 (\d{3})", body.strip())
        if match is None or self._transferring is None or self._transferring.done():
            return
        status = int(match[1])
        if 200 <= status < 300:
            self._transferring.set_result(None)
        elif status >= 300:
            self._transferring.set_exception(SipError(f"The transfer was not answered ({status})."))


class _Ringing(IncomingCall):
    def __init__(self, line: SipLine, invite: Message, addr: Address, leg: SipLeg) -> None:
        super().__init__(number=leg.number, name=leg.name, called=_user(invite.get("to")) or None)
        self.line = line
        self.invite = invite
        self.addr = addr
        self.leg = leg

    async def answer(self) -> CallLeg:
        leg = self.leg
        offer = parse_sdp(self.invite.body) if self.invite.body else None
        if self.invite.body and offer is None:
            self.line.respond(self.invite, self.addr, 488, "Not Acceptable Here", leg)
            self.line.ringing.pop(leg.call_id, None)
            raise SipError("The caller's phone offers no G.711 audio.")
        await leg.open_rtp()
        if offer is not None:
            leg.set_media(offer)
        if self.gone.is_set():
            leg.mark_closed("the caller gave up")
            raise SipError("The caller gave up.")
        self.line.ringing.pop(leg.call_id, None)
        self.line.legs[leg.call_id] = leg
        self.line.accept(self.invite, self.addr, leg, leg.describe(answer=offer is not None))
        leg.start_audio()
        return leg

    async def reject(self, destination: str | None = None) -> None:
        if self.gone.is_set() or self.line.ringing.pop(self.leg.call_id, None) is None:
            return
        if destination:
            contact = [("Contact", f"<{self.line.uri_for(destination)}>")]
            self.line.respond(self.invite, self.addr, 302, "Moved Temporarily", self.leg, extra=contact)
        else:
            self.line.respond(self.invite, self.addr, 486, "Busy Here", self.leg)


# ── The line ───────────────────────────────────────────────────────────


class _Signalling(asyncio.DatagramProtocol):
    def __init__(self, line: SipLine) -> None:
        self.line = line

    def datagram_received(self, data: bytes, addr: Address) -> None:
        try:
            self.line.on_packet(data, addr)
        except Exception:
            logger.exception("SIP: could not handle a message from %s", addr[0])


class SipLine:
    def __init__(
        self, config: models.PhoneLineConfig, secret: str, on_incoming: Callable[[IncomingCall], Awaitable[None]]
    ) -> None:
        self.config = config
        self.server = (config.server or "").strip()
        self.domain = (config.domain or "").strip() or self.server
        self.username = (config.username or "").strip()
        self.state = "connecting"
        self.detail: str | None = None
        self.address: Address = ("0.0.0.0", 0)  # how the phone system reaches us
        self.legs: dict[str, SipLeg] = {}
        self.ringing: dict[str, _Ringing] = {}
        self._secret = secret
        self._on_incoming = on_incoming
        self._server_addr: Address = ("0.0.0.0", 0)
        self._trusted: set[str] = set()
        self._local_ip = ""
        self._transport: asyncio.DatagramTransport | None = None
        self._waiting: dict[tuple[str, str], Callable[[Message], None]] = {}
        self._replies: dict[tuple[str, str], bytes] = {}
        self._nonce_uses: dict[str, int] = {}
        self._register_id = secrets.token_hex(12)
        self._register_cseq = random.randint(1, 5000)
        self._expires = _REGISTER_EXPIRES_S
        self._registered = False
        self._tasks: set[asyncio.Task] = set()
        self._goodbyes: set[asyncio.Task] = set()  # cancelling calls nobody answered

    @property
    def identity(self) -> str:
        return f"<sip:{quote(self.username, safe='+*')}@{self.domain}>"

    @property
    def contact(self) -> str:
        return f"<sip:{quote(self.username, safe='+*')}@{self.address[0]}:{self.address[1]}>"

    def uri_for(self, destination: str) -> str:
        return f"sip:{quote(destination, safe='+*')}@{self.domain}"

    def trusts(self, ip: str) -> bool:
        return ip in self._trusted

    # ── Lifecycle ──────────────────────────────────────────────────────

    async def start(self) -> None:
        self._spawn(self._stay_connected())

    async def stop(self) -> None:
        for ringing in list(self.ringing.values()):
            await ringing.reject()
        await asyncio.gather(*(leg.hangup() for leg in list(self.legs.values())), return_exceptions=True)
        if self._registered:
            with contextlib.suppress(SipError, TimeoutError):
                await asyncio.wait_for(self._register(0), 2)
        if self._goodbyes:
            await asyncio.wait(self._goodbyes, timeout=2)
        for task in list(self._tasks):
            task.cancel()
        await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._transport is not None:
            self._transport.close()
            self._transport = None
        self.state = "off"

    def _spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _later(self, table: dict, key: tuple[str, str]) -> None:
        asyncio.get_running_loop().call_later(_LINGER_S, table.pop, key, None)

    async def _stay_connected(self) -> None:
        delay = 2.0
        while True:
            try:
                await self._open()
                if self.config.register_with_server:
                    await self._register(self._expires)
                    self._registered = True
                    pause = min(max(self._expires / 2, 15), 120)
                else:
                    await self._ping()
                    pause = 30
                if self.state != "ready":
                    logger.info("SIP: %s@%s is ready", self.username, self.domain)
                self.state, self.detail, delay = "ready", None, 2.0
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if not isinstance(exc, SipError | OSError):
                    logger.exception("SIP: connection attempt failed")
                self.state = "error"
                self.detail = str(exc) if isinstance(exc, SipError) else f"Network problem: {exc}"
                logger.warning("SIP: %s Trying again in %.0f s.", self.detail, delay)
                pause, delay = delay, min(delay * 2, _RETRY_MAX_S)
            while pause > 0:
                step = min(pause, _KEEPALIVE_S)
                await asyncio.sleep(step)
                pause -= step
                if self._transport is not None:
                    self._transport.sendto(b"\r\n\r\n", self._server_addr)  # keep NAT open

    async def _open(self) -> None:
        """Resolve the server and listen on the interface that reaches it."""
        loop = asyncio.get_running_loop()
        try:
            found = await loop.getaddrinfo(self.server, self.config.port, family=socket.AF_INET, type=socket.SOCK_DGRAM)
        except OSError as exc:
            raise SipError(f"Can't find the SIP server '{self.server}'.") from exc
        addresses = [info[4] for info in found]
        if self._server_addr not in addresses:
            self._server_addr = addresses[0]
        self._trusted = {a[0] for a in addresses} | set(self.config.allowed_addresses)
        with contextlib.closing(socket.socket(socket.AF_INET, socket.SOCK_DGRAM)) as probe:
            probe.connect(self._server_addr)
            local_ip = probe.getsockname()[0]
        if self._transport is not None and (local_ip == self._local_ip or self.legs):
            return
        if self._transport is not None:
            self._transport.close()
        try:
            self._transport, _ = await loop.create_datagram_endpoint(
                lambda: _Signalling(self), local_addr=(local_ip, self.config.local_port)
            )
        except OSError as exc:
            self._transport = None
            raise SipError(f"Can't listen on UDP port {self.config.local_port}: {exc.strerror or exc}") from exc
        self._local_ip = local_ip
        self.address = (self.config.public_address or local_ip, self._transport.get_extra_info("sockname")[1])

    async def open_rtp_socket(self, factory: Callable[[], asyncio.DatagramProtocol]):
        low, high = self.config.rtp_port_min, self.config.rtp_port_max
        ports = list(range(low + low % 2, high + 1, 2)) if low else [0]
        random.shuffle(ports)
        loop = asyncio.get_running_loop()
        for port in ports:
            with contextlib.suppress(OSError):
                transport, _ = await loop.create_datagram_endpoint(factory, local_addr=(self._local_ip, port))
                return transport, transport.get_extra_info("sockname")[1]
        raise SipError("Every audio port in the configured range is in use.")

    # ── Registration ───────────────────────────────────────────────────

    async def _register(self, expires: int) -> None:
        def build() -> Message:
            self._register_cseq += 1
            return Message(
                f"REGISTER sip:{self.domain} SIP/2.0",
                [
                    ("Max-Forwards", "70"),
                    ("From", f"{self.identity};tag={self._register_id[:12]}"),
                    ("To", self.identity),
                    ("Call-ID", self._register_id),
                    ("CSeq", f"{self._register_cseq} REGISTER"),
                    ("Contact", f"{self.contact};expires={expires}"),
                    ("Expires", str(expires)),
                    ("User-Agent", _USER_AGENT),
                    ("Allow", _ALLOW),
                ],
            )

        reply = await self.send_authorized(build)
        if reply.status == 423 and reply.get("min-expires").isdigit():
            self._expires = int(reply.get("min-expires"))
            raise SipError("The server wants a longer registration time.")
        if reply.status in (401, 403, 404, 407):
            raise SipError(f"The server rejected the user name or password ({reply.status}).")
        if not 200 <= reply.status < 300:
            raise SipError(f"The server refused the registration ({reply.status} {reply.reason}).")
        if expires:
            mine = next((c for c in reply.get_all("contact") if _uri(c) == _uri(self.contact)), "")
            granted = _param(mine, "expires") or reply.get("expires")
            self._expires = max(30, int(granted)) if granted.isdigit() else expires

    async def _ping(self) -> None:
        self._register_cseq += 1
        await self.send(
            Message(
                f"OPTIONS sip:{self.domain} SIP/2.0",
                [
                    ("Max-Forwards", "70"),
                    ("From", f"{self.identity};tag={secrets.token_hex(6)}"),
                    ("To", f"<sip:{self.domain}>"),
                    ("Call-ID", secrets.token_hex(12)),
                    ("CSeq", f"{self._register_cseq} OPTIONS"),
                    ("Contact", self.contact),
                    ("User-Agent", _USER_AGENT),
                ],
            )
        )  # any answer at all means it is there

    # ── Sending ────────────────────────────────────────────────────────

    def _stamp_via(self, message: Message, branch: str | None = None) -> str:
        branch = branch or f"z9hG4bK{secrets.token_hex(10)}"
        host, port = self.address
        message.headers.insert(0, ("Via", f"SIP/2.0/UDP {host}:{port};rport;branch={branch}"))
        return branch

    def _write(self, data: bytes, addr: Address | None = None) -> None:
        if self._transport is not None:
            self._transport.sendto(data, addr or self._server_addr)

    async def send(self, message: Message) -> Message:
        """Send a request (not INVITE) and wait for its final reply."""
        key = (self._stamp_via(message), message.method)
        replies: asyncio.Queue[Message] = asyncio.Queue()
        self._waiting[key] = replies.put_nowait
        data = message.encode()
        loop = asyncio.get_running_loop()
        deadline, wait = loop.time() + _REPLY_TIMEOUT_S, T1
        try:
            while loop.time() < deadline:
                self._write(data)
                resend_at = min(loop.time() + wait, deadline)
                while (left := resend_at - loop.time()) > 0:
                    with contextlib.suppress(TimeoutError):
                        reply = await asyncio.wait_for(replies.get(), left)
                        if reply.status >= 200:
                            return reply
                wait = min(wait * 2, T2)
        finally:
            self._waiting.pop(key, None)
        raise SipError(f"The SIP server at {self._server_addr[0]}:{self._server_addr[1]} does not answer.")

    def _authorization(self, reply: Message, method: str, uri: str) -> tuple[str, str] | None:
        asked, answer = (
            ("www-authenticate", "Authorization")
            if reply.status == 401
            else ("proxy-authenticate", "Proxy-Authorization")
        )
        # One challenge per header line; they contain commas themselves.
        challenges = [v for n, v in reply.headers if n == asked]
        for challenge in sorted(challenges, key=lambda c: "sha-256" not in c.lower()):
            nonce = re.search(r'nonce="([^"]*)"', challenge)
            uses = self._nonce_uses.get(nonce[1], 0) + 1 if nonce else 1
            value = digest(
                challenge,
                method=method,
                uri=uri,
                username=(self.config.auth_username or "").strip() or self.username,
                password=self._secret,
                count=uses,
            )
            if value:
                if nonce:
                    self._nonce_uses = {**dict(list(self._nonce_uses.items())[-20:]), nonce[1]: uses}
                return answer, value
        return None

    async def send_authorized(self, build: Callable[[], Message]) -> Message:
        """Send, and answer the password challenge if there is one."""
        message = build()
        reply = await self.send(message)
        for _ in range(2):  # a second challenge can be a nonce that just expired
            if reply.status not in (401, 407):
                break
            login = self._authorization(reply, message.method, message.start.split()[1])
            if login is None:
                raise SipError("The server asks for a kind of login this client doesn't support.")
            message = build()
            message.headers.append(login)
            previous, reply = reply, await self.send(message)
            if reply.status == previous.status and "stale=true" not in str(reply.headers).lower():
                break
        return reply

    def respond(
        self,
        request: Message,
        addr: Address,
        status: int,
        reason: str,
        leg: SipLeg | None = None,
        *,
        extra: list[tuple[str, str]] | None = None,
        body: bytes = b"",
    ) -> bytes:
        vias = request.get_all("via")
        top = re.sub(r";rport(?=;|$)", "", vias[0], count=1)
        headers = [("Via", f"{top};received={addr[0]};rport={addr[1]}"), *(("Via", v) for v in vias[1:])]
        headers += [("Record-Route", r) for r in request.get_all("record-route")]
        to = request.get("to")
        if leg is not None and status > 100 and not _param(to, "tag"):
            to = f"{to};tag={leg.local_tag}"
        headers += [("From", request.get("from")), ("To", to), ("Call-ID", request.get("call-id"))]
        headers += [("CSeq", request.get("cseq")), ("User-Agent", _USER_AGENT), *(extra or [])]
        if body:
            headers.append(("Content-Type", "application/sdp"))
        data = Message(f"SIP/2.0 {status} {reason}", headers, body).encode()
        key = (request.branch, request.method)
        if key not in self._replies:
            self._later(self._replies, key)
        self._replies[key] = data
        self._write(data, addr)
        return data

    def accept(self, invite: Message, addr: Address, leg: SipLeg, sdp: bytes) -> None:
        """200 to an INVITE, repeated until it is acknowledged."""
        extra = [("Contact", self.contact), ("Allow", _ALLOW)]
        data = self.respond(invite, addr, 200, "OK", leg, extra=extra, body=sdp)
        leg.acked.clear()

        async def repeat() -> None:
            wait, waited = T1, 0.0
            while waited < _LINGER_S and not leg.closed.is_set():
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(leg.acked.wait(), wait)
                    return
                waited += wait
                wait = min(wait * 2, T2)
                self._write(data, addr)
            if not leg.closed.is_set():
                logger.warning("SIP: our answer was never acknowledged")
                leg.acked.set()
                await leg.hangup()

        self._spawn(repeat())

    # ── Receiving ──────────────────────────────────────────────────────

    def on_packet(self, data: bytes, addr: Address) -> None:
        if not self.trusts(addr[0]) or not data.strip():
            return
        message = Message.parse(data)
        if message is None:
            return
        if message.status:
            handler = self._waiting.get((message.branch, message.method))
            if handler is not None:
                handler(message)
            return
        method = message.method
        if method == "ACK":
            self._on_ack(message)
            return
        repeat = self._replies.get((message.branch, method))
        if repeat is not None:
            self._write(repeat, addr)
            return
        leg = self.legs.get(message.get("call-id"))
        inside = bool(_param(message.get("to"), "tag"))
        if method == "CANCEL":
            self._on_cancel(message, addr)
        elif method == "OPTIONS":
            self.respond(message, addr, 200, "OK", extra=[("Allow", _ALLOW), ("Accept", "application/sdp")])
        elif method == "INVITE" and not inside:
            self._on_invite(message, addr)
        elif leg is None or _param(message.get("from"), "tag") != leg.remote_tag:
            if method == "NOTIFY" and not inside:
                self.respond(message, addr, 200, "OK")  # unsolicited: voicemail lamps and the like
            else:
                self.respond(message, addr, 481, "Call/Transaction Does Not Exist")
        elif message.cseq < leg.remote_cseq:
            self.respond(message, addr, 500, "Server Internal Error")
        else:
            leg.remote_cseq = message.cseq
            self._on_dialog_request(leg, message, addr)

    def _on_dialog_request(self, leg: SipLeg, message: Message, addr: Address) -> None:
        method = message.method
        if method == "BYE":
            self.respond(message, addr, 200, "OK")
            leg.mark_closed("the other side hung up")
        elif method in ("INVITE", "UPDATE"):
            media = parse_sdp(message.body) if message.body else None
            if message.body and media is None:
                self.respond(message, addr, 488, "Not Acceptable Here")
                return
            if message.get("contact"):
                leg.target = _uri(message.get_all("contact")[0])
            if media is not None:
                leg.set_media(media)
            if method == "INVITE":
                self.accept(message, addr, leg, leg.describe(answer=media is not None))
            else:
                sdp = leg.describe(answer=True) if media is not None else b""
                self.respond(message, addr, 200, "OK", extra=[("Contact", self.contact)], body=sdp)
        elif method in ("INFO", "NOTIFY"):
            self.respond(message, addr, 200, "OK")
            if method == "NOTIFY" and message.get("event").lower().startswith("refer"):
                leg.on_transfer_progress(message.body)
        else:
            self.respond(message, addr, 405, "Method Not Allowed", extra=[("Allow", _ALLOW)])

    def _on_ack(self, message: Message) -> None:
        leg = self.legs.get(message.get("call-id"))
        if leg is None:
            return
        leg.acked.set()
        if message.body and (media := parse_sdp(message.body)) is not None:
            leg.set_media(media)  # we made the offer in our 200; this is the answer

    def _on_cancel(self, message: Message, addr: Address) -> None:
        self.respond(message, addr, 200, "OK")
        ringing = self.ringing.get(message.get("call-id"))
        if ringing is not None and ringing.invite.branch == message.branch:
            del self.ringing[ringing.leg.call_id]
            self.respond(ringing.invite, ringing.addr, 487, "Request Terminated", ringing.leg)
            ringing.gone.set()

    def _on_invite(self, message: Message, addr: Address) -> None:
        call_id = message.get("call-id")
        if call_id in self.ringing or call_id in self.legs:
            self.respond(message, addr, 482, "Loop Detected")
            return
        asserted = next((v for v in message.get_all("p-asserted-identity") if _user(v)), message.get("from"))
        hidden = "id" in message.get("privacy").lower().split(";") or _user(asserted).lower() in ("anonymous", "")
        leg = SipLeg(
            self,
            call_id,
            number=None if hidden else _user(asserted),
            name=None if hidden else _display_name(asserted) or _display_name(message.get("from")),
        )
        leg.remote_tag = _param(message.get("from"), "tag")
        leg.local = re.sub(r";\s*tag=[^;]*", "", message.get("to"))
        leg.remote = re.sub(r";\s*tag=[^;]*", "", message.get("from"))
        leg.target = _uri((message.get_all("contact") or [message.get("from")])[0])
        leg.routes = message.get_all("record-route")
        leg.remote_cseq = message.cseq
        ringing = _Ringing(self, message, addr, leg)
        self.ringing[call_id] = ringing
        self.respond(message, addr, 180, "Ringing", leg, extra=[("Contact", self.contact)])
        self._spawn(self._on_incoming(ringing))

    def forget(self, leg: SipLeg) -> None:
        self.legs.pop(leg.call_id, None)

    # ── Dialling ───────────────────────────────────────────────────────

    async def dial(self, destination: str, *, timeout: float) -> CallLeg:
        leg = SipLeg(self, f"{secrets.token_hex(12)}@{self.address[0]}", number=destination)
        leg.target = self.uri_for(destination)
        leg.local, leg.remote = self.identity, f"<{leg.target}>"
        try:
            await leg.open_rtp()
            await self._invite(leg, timeout)
        except BaseException as exc:
            leg.mark_closed("not connected")
            if isinstance(exc, SipError | OSError):
                raise DialError(str(exc), outcome="error") from exc
            raise
        leg.start_audio()
        return leg

    async def _invite(self, leg: SipLeg, timeout: float) -> None:
        sdp = leg.describe()
        login: tuple[str, str] | None = None
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout
        for attempt in range(3):
            extra = [("Allow", _ALLOW), ("Content-Type", "application/sdp"), *([login] if login else [])]
            invite = leg.request("INVITE", extra=extra)
            invite.body = sdp
            branch = self._stamp_via(invite)
            replies: asyncio.Queue[Message] = asyncio.Queue()
            key = (branch, "INVITE")
            self._waiting[key] = replies.put_nowait
            try:
                reply = await self._ring(leg, invite, branch, replies, deadline)
            except BaseException:
                # Whatever happens to that INVITE from here on is cleaned up
                # in the background: cancelled, or hung up if just answered.
                goodbye = self._spawn(self._abandon(leg, invite, branch, replies))
                self._goodbyes.add(goodbye)
                goodbye.add_done_callback(self._goodbyes.discard)
                raise
            self._later(self._waiting, key)
            if reply.status < 300:
                self._waiting[key] = lambda again: self._acknowledge(leg, again)
                self._establish(leg, reply)
                if leg.media is None:
                    self._spawn(self.send_authorized(lambda: leg.request("BYE")))
                    raise SipError("The phone system answered without usable G.711 audio.")
                self.legs[leg.call_id] = leg
                return
            refused = reply
            self._waiting[key] = partial(self._acknowledge_refusal, invite, branch)
            self._acknowledge_refusal(invite, branch, refused)
            if refused.status in (401, 407) and attempt < 2:
                stale = "stale=true" in str(refused.headers).lower()
                if login is None or stale:
                    login = self._authorization(refused, "INVITE", leg.target)
                    if login is not None:
                        continue
                raise SipError(f"The phone system rejected the user name or password ({refused.status}).")
            said = f"{refused.status} {refused.reason}".strip()
            if refused.status in _NOT_NOW:
                raise DialError(f"They didn't pick up, or the line was busy ({said}).")
            raise DialError(f"The phone system could not place the call ({said}).", outcome="error")

    async def _ring(
        self, leg: SipLeg, invite: Message, branch: str, replies: asyncio.Queue[Message], deadline: float
    ) -> Message:
        """Send an INVITE and wait for its final reply."""
        loop = asyncio.get_running_loop()
        data = invite.encode()
        heard = False
        wait, started = T1, loop.time()
        self._write(data)
        resend_at = loop.time() + wait
        while loop.time() < deadline:
            until = deadline if heard else min(resend_at, deadline)
            with contextlib.suppress(TimeoutError):
                reply = await asyncio.wait_for(replies.get(), max(0.001, until - loop.time()))
                if reply.status >= 200:
                    return reply
                heard = True
                continue
            if not heard:
                if loop.time() - started > _REPLY_TIMEOUT_S:
                    raise SipError(f"The SIP server at {self._server_addr[0]} does not answer.")
                self._write(data)
                wait *= 2
                resend_at = loop.time() + wait
        raise DialError("No answer.")

    async def _abandon(self, leg: SipLeg, invite: Message, branch: str, replies: asyncio.Queue[Message]) -> None:
        cancel = Message(
            invite.start.replace("INVITE", "CANCEL", 1),
            [
                (n, v.replace("INVITE", "CANCEL") if n == "CSeq" else v)
                for n, v in invite.headers
                if n in ("Via", "Max-Forwards", "Route", "From", "To", "Call-ID", "CSeq")
            ],
        )
        data = cancel.encode()
        loop = asyncio.get_running_loop()
        deadline = loop.time() + _REPLY_TIMEOUT_S
        try:
            while loop.time() < deadline:
                self._write(data)
                try:
                    reply = await asyncio.wait_for(replies.get(), T1 * 2)
                except TimeoutError:
                    continue
                if reply.status >= 300:
                    self._acknowledge_refusal(invite, branch, reply)
                    return
                if reply.status >= 200:  # answered at that very moment
                    self._establish(leg, reply)
                    with contextlib.suppress(SipError):
                        await self.send_authorized(lambda: leg.request("BYE"))
                    return
        finally:
            self._waiting.pop((branch, "INVITE"), None)

    def _establish(self, leg: SipLeg, reply: Message) -> None:
        leg.remote_tag = _param(reply.get("to"), "tag")
        if reply.get_all("contact"):
            leg.target = _uri(reply.get_all("contact")[0])
        leg.routes = list(reversed(reply.get_all("record-route")))
        leg.acked.set()
        self._acknowledge(leg, reply)
        media = parse_sdp(reply.body)
        if media is not None:
            leg.set_media(media)

    def _acknowledge(self, leg: SipLeg, reply: Message) -> None:
        if 200 <= reply.status < 300:
            ack = leg.request("ACK", cseq=reply.cseq)
            self._stamp_via(ack)
            self._write(ack.encode())

    def _acknowledge_refusal(self, invite: Message, branch: str, reply: Message) -> None:
        if reply.status < 300:
            return
        ack = Message(
            invite.start.replace("INVITE", "ACK", 1),
            [
                ("Max-Forwards", "70"),
                *((n, v) for n, v in invite.headers if n in ("Route", "From", "Call-ID")),
                ("To", reply.get("to")),
                ("CSeq", f"{reply.cseq} ACK"),
            ],
        )
        self._stamp_via(ack, branch)
        self._write(ack.encode())
