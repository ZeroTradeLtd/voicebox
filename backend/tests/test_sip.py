"""The SIP line driver against a tiny phone system on a local UDP port.

The same paths were run by hand against a real Asterisk 20; this keeps them
from breaking without needing one in CI.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import re
import struct
import time

import pytest

from backend import models
from backend.services import sip
from backend.services.call_audio import pcm_to_alaw, pcm_to_ulaw, ulaw_to_pcm
from backend.services.phone_leg import DialError
from backend.tests.fake_3cx import pitch, tone

PASSWORD = "s3cret"


async def until(condition, seconds: float = 5) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.01)


class _Audio(asyncio.DatagramProtocol):
    def __init__(self) -> None:
        self.heard = b""
        self.packets: list[bytes] = []

    def datagram_received(self, data, addr) -> None:
        self.packets.append(data)
        self.heard += ulaw_to_pcm(data[12:])


class Pbx(asyncio.DatagramProtocol):
    """Just enough of a phone system to check the other end's manners."""

    def __init__(self) -> None:
        self.registered: str | None = None
        self.phone: tuple | None = None  # where the agent's phone listens
        self.requests: list[sip.Message] = []
        self.replies: list[sip.Message] = []
        self.drop_first = 0  # lose this many incoming packets
        self.refer_result = "200 OK"
        self.audio = _Audio()
        self.cseq = 10

    async def start(self) -> None:
        loop = asyncio.get_running_loop()
        self.transport, _ = await loop.create_datagram_endpoint(lambda: self, local_addr=("127.0.0.1", 0))
        self.port = self.transport.get_extra_info("sockname")[1]
        self.rtp, _ = await loop.create_datagram_endpoint(lambda: self.audio, local_addr=("127.0.0.1", 0))
        self.rtp_port = self.rtp.get_extra_info("sockname")[1]

    def stop(self) -> None:
        self.transport.close()
        self.rtp.close()

    def seen(self, method: str) -> list[sip.Message]:
        return [r for r in self.requests if r.method == method]

    # SIP

    def datagram_received(self, data: bytes, addr) -> None:
        if self.drop_first and data.strip():
            self.drop_first -= 1
            return
        message = sip.Message.parse(data)
        if message is None:
            return
        self.phone = addr
        if message.status:
            self.replies.append(message)
            if message.method == "INVITE" and message.status >= 200:
                self.send_in_dialog("ACK", message)
            return
        self.requests.append(message)
        getattr(self, f"on_{message.method.lower()}", lambda m: self.reply(m, "200 OK"))(message)

    def reply(self, request: sip.Message, status: str, *headers: tuple[str, str], body: bytes = b"") -> None:
        to = request.get("to")
        if ";tag=" not in to and not status.startswith("100"):
            to += ";tag=pbx"
        kept = [("Via", request.get("via")), ("From", request.get("from")), ("To", to)]
        kept += [("Call-ID", request.get("call-id")), ("CSeq", request.get("cseq")), *headers]
        self.transport.sendto(sip.Message(f"SIP/2.0 {status}", kept, body).encode(), self.phone)

    def authorized(self, request: sip.Message) -> bool:
        given = dict(re.findall(r'(\w+)="?([^",]+)"?', request.get("authorization")))
        if not given:
            return False

        def md5(text: str) -> str:
            return hashlib.md5(text.encode()).hexdigest()

        ha1, ha2 = md5(f"agent:pbx:{PASSWORD}"), md5(f"{request.method}:{given['uri']}")
        expected = md5(f"{ha1}:n0nce:{given['nc']}:{given['cnonce']}:auth:{ha2}")
        return given["response"] == expected and given["uri"] == request.start.split()[1]

    def challenge(self, request: sip.Message) -> None:
        self.reply(request, "401 Unauthorized", ("WWW-Authenticate", 'Digest realm="pbx", nonce="n0nce", qop="auth"'))

    def on_register(self, request: sip.Message) -> None:
        if not self.authorized(request):
            self.challenge(request)
            return
        contact = request.get("contact")
        self.registered = None if "expires=0" in contact else sip._uri(contact)
        self.reply(request, "200 OK", ("Contact", contact))

    def on_invite(self, request: sip.Message) -> None:
        if not self.authorized(request):
            self.challenge(request)
            return
        self.reply(request, "100 Trying")
        dialled = sip._user(request.start.split()[1])
        if dialled == "busy":
            self.reply(request, "486 Busy Here")
        elif dialled == "missing":
            self.reply(request, "404 Not Found")
        elif dialled == "silent":
            self.reply(request, "180 Ringing")
            self.pending = request
        else:
            self.answer(request)

    def answer(self, request: sip.Message) -> None:
        self.invite = request
        self.reply(request, "200 OK", ("Contact", f"<sip:pbx@127.0.0.1:{self.port}>"), body=self.sdp())

    def on_cancel(self, request: sip.Message) -> None:
        self.reply(request, "200 OK")
        self.reply(self.pending, "487 Request Terminated")

    def on_ack(self, request: sip.Message) -> None:
        pass

    def on_refer(self, request: sip.Message) -> None:
        self.reply(request, "202 Accepted")
        for progress in ("100 Trying", self.refer_result):
            self.notify(request, progress)

    def sdp(self, codec: int = 0, direction: str = "sendrecv") -> bytes:
        lines = ["v=0", "o=- 1 1 IN IP4 127.0.0.1", "s=-", "c=IN IP4 127.0.0.1", "t=0 0"]
        lines += [f"m=audio {self.rtp_port} RTP/AVP {codec} 101", f"a={direction}"]
        return ("\r\n".join(lines) + "\r\n").encode()

    # Calls towards the agent

    def _request(self, method: str, headers: list[tuple[str, str]], body: bytes = b"", branch: str = "") -> None:
        self.cseq += method not in ("ACK", "CANCEL")
        via = f"SIP/2.0/UDP 127.0.0.1:{self.port};rport;branch=z9hG4bK{branch or f'{method}{self.cseq}'}"
        head = [("Via", via), ("Max-Forwards", "70"), ("CSeq", f"{self.cseq} {method}"), *headers]
        self.transport.sendto(sip.Message(f"{method} sip:agent@x SIP/2.0", head, body).encode(), self.phone)

    def ring(self, caller: str = '"Jane Caller" <sip:+447700900123@pbx>', *extra: tuple[str, str]) -> None:
        self.incoming = [("From", f"{caller};tag=c1"), ("To", "<sip:agent@pbx>"), ("Call-ID", f"in-{self.cseq}")]
        contact = ("Contact", f"<sip:pbx@127.0.0.1:{self.port}>")
        # Every call is a transaction of its own; the same id twice is a repeat.
        self.ring_branch = f"ring{self.cseq}"
        self._request("INVITE", [*self.incoming, contact, *extra], self.sdp(), branch=self.ring_branch)

    def cancel(self) -> None:
        self._request("CANCEL", self.incoming, branch=self.ring_branch)

    def send_in_dialog(self, method: str, reply: sip.Message, body: bytes = b"") -> None:
        kept = [("From", reply.get("from")), ("To", reply.get("to")), ("Call-ID", reply.get("call-id"))]
        self._request(method, kept, body)

    def notify(self, request: sip.Message, progress: str) -> None:
        kept = [("From", request.get("to")), ("To", request.get("from")), ("Call-ID", request.get("call-id"))]
        self._request("NOTIFY", [*kept, ("Event", "refer")], f"SIP/2.0 {progress}\r\n".encode())

    def hang_up_on_agent(self) -> None:
        self.notify_free = [("From", self.invite.get("to") + ";tag=pbx"), ("To", self.invite.get("from"))]
        self._request("BYE", [*self.notify_free, ("Call-ID", self.invite.get("call-id"))])

    async def speak(self, port: int, pcm: bytes, encode=pcm_to_ulaw, kind: int = 0, transport=None) -> None:
        for i in range(0, len(pcm), 320):
            header = struct.pack("!BBHII", 0x80, kind, i // 320, i // 2, 7)
            (transport or self.rtp).sendto(header + encode(pcm[i : i + 320]), ("127.0.0.1", port))
            await asyncio.sleep(0.005)


@contextlib.asynccontextmanager
async def phone(password: str = PASSWORD, **settings):
    pbx, calls = Pbx(), asyncio.Queue()
    await pbx.start()
    pbx.drop_first = settings.pop("drop_first", 0)

    async def on_incoming(call) -> None:
        calls.put_nowait(call)

    config = models.PhoneLineConfig(server="127.0.0.1", port=pbx.port, username="agent", **settings)
    line = sip.SipLine(config, password, on_incoming)
    await line.start()
    await until(lambda: line.state != "connecting")
    try:
        yield pbx, line, calls
    finally:
        await line.stop()
        pbx.stop()


def test_digest_matches_the_published_examples():
    """RFC 2617 section 3.5 and RFC 7616 section 3.9.1."""
    old = 'Digest realm="testrealm@host.com", qop="auth,auth-int", nonce="dcd98b7102dd2f0e8b11d0f600bfb0c093", opaque="5c"'
    who = {"method": "GET", "uri": "/dir/index.html", "username": "Mufasa"}
    answer = sip.digest(old, password="Circle Of Life", cnonce="0a4f113b", **who)
    assert 'response="6629fae49393a05397450978507c4ef1"' in answer
    assert 'opaque="5c"' in answer
    new = (
        'Digest realm="http-auth@example.org", qop="auth, auth-int", algorithm=SHA-256, '
        'nonce="7ypf/xlj9XXwfDPEoM4URrv/xwf94BcCAzFZH4GiTo0v", opaque="FQhe/qaU925kfnzjCev0ciny7QMkPqMAFRtzCUYo5tdS"'
    )
    cnonce = "f2/wE4q74E6zIJEtWaHKaf5wv/H5QzzpXusqGemxURZJ"
    answer = sip.digest(new, password="Circle of Life", cnonce=cnonce, **who)
    assert 'response="753927fa0e85d155564e2e272a28d1802ca10daf4496794697cf8db5856cb6c1"' in answer
    assert sip.digest('Digest realm="x", nonce="y", algorithm=SHA-512-256', password="p", **who) is None


def test_registers_and_signs_off():
    async def go() -> None:
        async with phone() as (pbx, line, _calls):
            assert line.state == "ready"
            assert pbx.registered.startswith("sip:agent@127.0.0.1:")
        assert pbx.registered is None

    asyncio.run(go())


def test_wrong_password_is_explained():
    async def go() -> None:
        async with phone(password="nope") as (_pbx, line, _calls):
            assert line.state == "error"
            assert "password" in line.detail

    asyncio.run(go())


def test_lost_packets_are_sent_again():
    async def go() -> None:
        async with phone(drop_first=2) as (_pbx, line, _calls):
            assert line.state == "ready"

    asyncio.run(go())


def test_dials_out_talks_and_hangs_up():
    async def go() -> None:
        async with phone() as (pbx, line, _calls):
            leg = await line.dial("+442079460000", timeout=5)
            assert pbx.invite.start == "INVITE sip:+442079460000@127.0.0.1 SIP/2.0"
            await until(lambda: pbx.seen("ACK"))
            leg.play(tone(1000, 0.6))
            offered = sip.parse_sdp(pbx.invite.body)
            await pbx.speak(offered.address[1], tone(440, 0.5))
            heard = b"".join([await leg.read() for _ in range(25)])
            assert abs(pitch(heard) - 440) < 10
            await leg.drained()
            spoken = pbx.audio.heard
            start = next(i for i in range(0, len(spoken), 320) if any(spoken[i : i + 320]))
            assert abs(pitch(spoken[start : start + 8000]) - 1000) < 10
            numbers = [struct.unpack_from("!H", p, 2)[0] for p in pbx.audio.packets]
            assert numbers == [(numbers[0] + i) & 0xFFFF for i in range(len(numbers))]
            await leg.hangup()
            assert len(pbx.seen("BYE")) == 1

    asyncio.run(go())


@pytest.mark.parametrize(("number", "outcome"), [("busy", "no_answer"), ("missing", "error"), ("silent", "no_answer")])
def test_failed_dials_say_why_and_leave_nothing_behind(number, outcome):
    async def go() -> None:
        async with phone() as (pbx, line, _calls):
            with pytest.raises(DialError) as caught:
                await line.dial(number, timeout=0.6)
            assert caught.value.outcome == outcome
            # Every final answer is acknowledged; an unanswered call is cancelled first.
            await until(lambda: len(pbx.seen("ACK")) == 2)
            assert len(pbx.seen("CANCEL")) == (number == "silent")
            assert not line.legs

    asyncio.run(go())


def test_remote_hang_up():
    async def go() -> None:
        async with phone() as (pbx, line, _calls):
            leg = await line.dial("100", timeout=5)
            pbx.hang_up_on_agent()
            await asyncio.wait_for(leg.closed.wait(), 2)
            assert leg.close_reason == "the other side hung up"
            await leg.hangup()
            assert not pbx.seen("BYE")

    asyncio.run(go())


def test_answers_an_incoming_call():
    async def go() -> None:
        async with phone() as (pbx, _line, calls):
            pbx.ring()
            call = await asyncio.wait_for(calls.get(), 2)
            assert (call.number, call.name) == ("+447700900123", "Jane Caller")
            leg = await call.answer()
            await until(lambda: any(r.status == 200 and r.method == "INVITE" for r in pbx.replies))
            ours = sip.parse_sdp(next(r for r in pbx.replies if r.status == 200).body)
            assert ours.codec == 0, "answers with the codec that was offered"
            await pbx.speak(ours.address[1], tone(440, 0.4), pcm_to_alaw, 8)
            assert abs(pitch(b"".join([await leg.read() for _ in range(20)])) - 440) < 12
            await leg.hangup()
            assert pbx.seen("BYE")

    asyncio.run(go())


def test_caller_giving_up_and_being_turned_away():
    async def go() -> None:
        async with phone() as (pbx, line, calls):
            pbx.ring()
            call = await asyncio.wait_for(calls.get(), 2)
            pbx.cancel()
            await asyncio.wait_for(call.gone.wait(), 2)
            await until(lambda: any(r.status == 487 for r in pbx.replies))
            pbx.ring("<sip:anonymous@anonymous.invalid>", ("Privacy", "id"))
            call = await asyncio.wait_for(calls.get(), 2)
            assert call.number is None
            await call.reject("800")
            await until(lambda: any(r.status == 302 for r in pbx.replies))
            assert "sip:800@" in next(r for r in pbx.replies if r.status == 302).get("contact")
            assert not line.ringing

    asyncio.run(go())


def test_transfer_waits_for_the_new_person():
    async def go() -> None:
        async with phone() as (pbx, line, _calls):
            leg = await line.dial("100", timeout=5)
            pbx.refer_result = "486 Busy Here"
            with pytest.raises(sip.SipError, match="486"):
                await leg.transfer("300")
            assert not leg.closed.is_set(), "the caller stays with the agent"
            pbx.refer_result = "200 OK"
            await leg.transfer("300")
            assert pbx.seen("REFER")[-1].get("refer-to") == "<sip:300@127.0.0.1>"
            assert pbx.seen("BYE")

    asyncio.run(go())


def test_strangers_cannot_speak_into_a_call():
    """Signalling and audio are only taken from the phone system."""

    async def go() -> None:
        async with phone() as (_pbx, line, calls):
            leg = await line.dial("100", timeout=5)
            leg.on_rtp(struct.pack("!BBHII", 0x80, 0, 1, 1, 1) + b"\x00" * 160, ("203.0.113.9", 4000))
            assert leg._in.empty()
            before = dict(line.ringing)
            line.on_packet(b"INVITE sip:agent@x SIP/2.0\r\n\r\n", ("203.0.113.9", 5060))
            assert line.ringing == before
            assert calls.empty()
            await leg.hangup()

    asyncio.run(go())


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        (b"c=IN IP4 10.0.0.5\r\nm=audio 4000 RTP/AVP 18 8 0\r\na=sendonly\r\n", (("10.0.0.5", 4000), 8, "sendonly")),
        (b"c=IN IP4 0.0.0.0\r\nm=audio 4000 RTP/AVP 0\r\n", (("0.0.0.0", 4000), 0, "inactive")),
        (b"c=IN IP4 10.0.0.5\r\nm=audio 4000 RTP/AVP 18\r\n", None),
        (b"c=IN IP4 10.0.0.5\r\nm=audio 4000 RTP/SAVP 0\r\n", None),
        (b"c=IN IP6 ::1\r\nm=audio 4000 RTP/AVP 0\r\n", None),
        (b"garbage", None),
    ],
)
def test_reads_audio_offers(body, expected):
    media = sip.parse_sdp(body)
    assert (media and (media.address, media.codec, media.direction)) == expected


def test_malformed_messages_are_ignored():
    for junk in (b"", b"\x00\xff", b"INVITE", b"SIP/2.0 200 OK\r\n\r\n", b"BYE sip:x SIP/2.0\r\nVia: x\r\n\r\n"):
        assert sip.Message.parse(junk) is None


@pytest.mark.parametrize(
    ("settings", "problem"),
    [
        ({"username": "a"}, "server"),
        ({"server": "sip:pbx", "username": "a"}, "server"),
        ({"server": "pbx"}, "user name"),
        ({"server": "pbx", "username": 'a"b'}, "quotes"),
        ({"server": "pbx", "username": "a", "public_address": "home"}, "IPv4"),
        ({"server": "pbx", "username": "a", "rtp_port_min": 9000, "rtp_port_max": 9000}, "port range"),
    ],
)
def test_settings_are_checked(settings, problem):
    with pytest.raises(ValueError, match=problem):
        sip.validate(models.PhoneLineConfig(**settings))
