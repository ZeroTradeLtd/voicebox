"""The 3CX line driver against a fake Call Control API on a local port."""

from __future__ import annotations

import asyncio
import contextlib
import time

import pytest

from backend import models
from backend.services import threecx
from backend.services.phone_leg import DialError
from backend.tests.fake_3cx import DN, KEY, Fake3CX, pitch, tone


async def until(condition, seconds: float = 5) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.01)


@contextlib.asynccontextmanager
async def connected(pbx: Fake3CX, key: str = KEY):
    calls: asyncio.Queue = asyncio.Queue()

    async def on_incoming(call) -> None:
        calls.put_nowait(call)

    async with pbx.running():
        line = threecx.ThreeCXLine(models.PhoneLineConfig(pbx_url=pbx.url, route_point=DN), key, on_incoming)
        await line.start()
        await until(lambda: line.state != "connecting")
        try:
            yield line, calls
        finally:
            await line.stop()


async def listen(leg, seconds: float) -> bytes:
    heard = b""
    while len(heard) < seconds * 16000 and (frame := await leg.read()) is not None:
        heard += frame
    return heard


def test_answers_a_call_and_exchanges_audio():
    async def go() -> None:
        pbx = Fake3CX()
        async with connected(pbx) as (line, calls):
            assert line.state == "ready"
            pid = await pbx.ring()
            call = await asyncio.wait_for(calls.get(), 3)
            assert (call.number, call.name, call.called) == ("+447700900123", "Jane Caller", "442071234567")
            leg = await call.answer()
            leg.play(tone(1000, 1))
            assert abs(pitch(await listen(leg, 1.2)) - 440) < 8
            await leg.drained()
            await until(lambda: len(pbx.heard[pid]) > 16000)
            sent = bytes(pbx.heard[pid])
            first = next(i for i in range(0, len(sent), 320) if any(sent[i : i + 320]))
            assert abs(pitch(sent[first : first + 14400]) - 1000) < 8
            assert len(sent) % 320 == 0
            # Silence keeps flowing when there is nothing to say.
            before = len(pbx.heard[pid])
            await asyncio.sleep(0.3)
            assert len(pbx.heard[pid]) - before >= 320 * 8
            await leg.hangup()
            assert ("drop", pid, None) in pbx.actions
            assert pid not in pbx.calls

    asyncio.run(go())


def test_remote_hang_up_and_giving_up_are_noticed():
    async def go() -> None:
        pbx = Fake3CX()
        async with connected(pbx) as (_line, calls):
            leg = await (await _ring(pbx, calls)).answer()
            await pbx.hang_up(leg.id)
            await asyncio.wait_for(leg.closed.wait(), 2)
            assert await leg.read() is None or leg.closed.is_set()
            call = await _ring(pbx, calls)
            await pbx.hang_up(call.id)
            await asyncio.wait_for(call.gone.wait(), 2)

    async def _ring(pbx, calls):
        await pbx.ring()
        return await asyncio.wait_for(calls.get(), 3)

    asyncio.run(go())


@pytest.mark.parametrize("without_id", [False, True])
def test_dials_out(without_id):
    """3CX may or may not say which call it created; both must work."""

    async def go() -> None:
        pbx = Fake3CX()
        pbx.accepted_without_id = without_id
        async with connected(pbx) as (line, calls):
            leg = await line.dial("+442079460000", timeout=5)
            assert pbx.actions[0] == ("makecall", "+442079460000")
            assert abs(pitch(await listen(leg, 0.5)) - 440) < 10
            assert calls.empty(), "our own call must not look like an incoming one"
            await leg.hangup()

    asyncio.run(go())


def test_someone_calling_in_while_we_dial_is_still_answered():
    async def go() -> None:
        pbx = Fake3CX()
        pbx.on_dial = "ignore"
        async with connected(pbx) as (line, calls):
            dialling = asyncio.create_task(line.dial("+442079460000", timeout=1.5))
            await until(lambda: pbx.actions)
            pid = await pbx.ring()
            call = await asyncio.wait_for(calls.get(), 3)
            assert call.id == pid
            with pytest.raises(DialError):
                await dialling

    asyncio.run(go())


@pytest.mark.parametrize(
    ("behaviour", "outcome"), [("busy", "no_answer"), ("ignore", "no_answer"), ("reject", "error")]
)
def test_failed_dials_say_why(behaviour, outcome):
    async def go() -> None:
        pbx = Fake3CX()
        pbx.on_dial = behaviour
        async with connected(pbx) as (line, _calls):
            with pytest.raises(DialError) as caught:
                await line.dial("+442079460000", timeout=0.8)
            assert caught.value.outcome == outcome
            assert not pbx.calls, "nothing may be left ringing"

    asyncio.run(go())


def test_transfer_and_refused_transfer():
    async def go() -> None:
        pbx = Fake3CX()
        async with connected(pbx) as (line, _calls):
            leg = await line.dial("+442079460000", timeout=5)
            with pytest.raises(threecx.ThreeCXError, match="No such extension"):
                await leg.transfer("999")
            assert not leg.closed.is_set(), "the caller stays with the agent"
            await leg.transfer("101")
            assert ("transferto", leg.id, "101") in pbx.actions
            assert leg.closed.is_set()

    asyncio.run(go())


def test_reject_with_and_without_a_destination():
    async def go() -> None:
        pbx = Fake3CX()
        async with connected(pbx) as (_line, calls):
            pid = await pbx.ring()
            await (await calls.get()).reject("800")
            assert ("divert", pid, "800") in pbx.actions
            pid = await pbx.ring()
            await (await calls.get()).reject()
            assert ("drop", pid, None) in pbx.actions

    asyncio.run(go())


def test_upload_is_reopened_when_3cx_ends_it():
    async def go() -> None:
        pbx = Fake3CX()
        pbx.cut_upload_after = 3200
        async with connected(pbx) as (line, _calls):
            leg = await line.dial("+442079460000", timeout=5)
            await until(lambda: pbx.uploads.get(leg.id, 0) >= 2 and len(pbx.heard[leg.id]) > 6400)
            await leg.hangup()

    asyncio.run(go())


def test_missed_events_are_recovered():
    async def go() -> None:
        pbx = Fake3CX()
        async with connected(pbx) as (line, calls):
            leg = await line.dial("+442079460000", timeout=5)
            # Two things happen while the socket is deaf; then a later event
            # arrives with a gap in the numbering.
            pbx.calls.pop(leg.id)
            missed = pbx._add(status="Ringing", party_caller_id="+447700900999")
            await pbx.push(3, 1, skip=2)
            await asyncio.wait_for(leg.closed.wait(), 3)
            assert (await asyncio.wait_for(calls.get(), 3)).id == missed

    asyncio.run(go())


def test_expired_token_is_renewed():
    async def go() -> None:
        pbx = Fake3CX()
        async with connected(pbx) as (line, _calls):
            issued = pbx.issued
            pbx.tokens = set()
            leg = await line.dial("+442079460000", timeout=5)
            assert pbx.issued == issued + 1
            await leg.hangup()

    asyncio.run(go())


def test_wrong_key_and_wrong_kind_of_extension_are_explained():
    async def go() -> None:
        async with connected(Fake3CX(), key="nope") as (line, _calls):
            assert line.state == "error"
            assert "API key" in line.detail
        pbx = Fake3CX()
        pbx.dn_type = "Wextension"
        async with connected(pbx) as (line, _calls):
            assert line.state == "error"
            assert "ordinary 3CX extension" in line.detail

    asyncio.run(go())


@pytest.mark.parametrize(
    ("config", "problem"),
    [
        ({"route_point": "bot"}, "web address"),
        ({"pbx_url": "http://pbx.example.com", "route_point": "bot"}, "https"),
        ({"pbx_url": "https://pbx.example.com"}, "Client ID"),
    ],
)
def test_settings_are_checked(config, problem):
    with pytest.raises(ValueError, match=problem):
        threecx.validate(models.PhoneLineConfig(**config))
