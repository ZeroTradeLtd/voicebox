"""Whole phone calls without a phone: a scripted caller speaks into the line
and the test hears what the agent says back.

Speech recognition, the language model and the voice are stand-ins. The
turn-taking, call bookkeeping and line handling are the real thing.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import wave

import numpy as np
import pytest

from backend import models
from backend.database.models import Call, Contact, Generation, PhoneLine
from backend.services import (
    live_call,
    phone_lines,
    telephony,
    voice_agent as core,
    voice_agent_runner as runner,
)
from backend.services.call_audio import FRAME_BYTES, level_db
from backend.services.phone_leg import CallLeg, DialError, IncomingCall
from backend.tests.conftest import _agent_payload, _contact
from backend.tests.fake_3cx import tone


async def until(condition, seconds: float = 6) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "timed out"
        await asyncio.sleep(0.01)


class Phone(CallLeg):
    """The other end of the line: what the caller says goes in through
    :meth:`say`, what the agent says is kept in ``heard``."""

    def __init__(self, said: list[str], number: str = "+447700900001") -> None:
        super().__init__(number=number)
        self.said = said  # what speech recognition will make of each utterance
        self.heard: list[bytes] = []
        self.transferred: list[str] = []
        self.refuse_transfer = False
        self.hung_up = False
        self._mouth: asyncio.Queue[bytes] = asyncio.Queue()
        self.start_audio()
        self._line = asyncio.create_task(self._speak())

    async def _speak(self) -> None:
        silence, due = b"\x00" * FRAME_BYTES, time.monotonic()
        while not self.closed.is_set():
            self.feed(silence if self._mouth.empty() else self._mouth.get_nowait())
            due += 0.02
            await asyncio.sleep(max(0, due - time.monotonic()))

    def say(self, text: str | None, seconds: float = 0.5) -> None:
        if text is not None:  # short greetings are never transcribed
            self.said.append(text)
        speech = tone(300, seconds)
        for i in range(0, len(speech), FRAME_BYTES):
            self._mouth.put_nowait(speech[i : i + FRAME_BYTES])

    @property
    def talking(self) -> bool:
        return bool(self.heard) and any(level_db(f) > -40 for f in self.heard[-3:])

    def heard_ms(self) -> int:
        return sum(20 for f in self.heard if level_db(f) > -40)

    async def _send_frame(self, frame: bytes) -> None:
        self.heard.append(frame)

    async def _hang_up(self) -> None:
        self.hung_up = True

    async def _transfer(self, destination: str) -> None:
        self.transferred.append(destination)
        if self.refuse_transfer:
            raise RuntimeError("603 Declined")


class Ringing(IncomingCall):
    def __init__(self, phone: Phone, **who) -> None:
        super().__init__(number=who.pop("number", phone.number), **who)
        self.phone = phone
        self.answered = False
        self.rejected: list[str | None] = []

    async def answer(self) -> Phone:
        self.answered = True
        return self.phone

    async def reject(self, destination=None) -> None:
        self.rejected.append(destination)


class Exchange:
    """A phone system that connects every call to a scripted phone."""

    def __init__(self, on_incoming) -> None:
        self.state, self.detail = "ready", None
        self.on_incoming = on_incoming
        self.dialled: list[str] = []
        self.pick_up: Phone | None = None
        self.refuse: Exception | None = None

    async def start(self) -> None: ...

    async def stop(self) -> None: ...

    async def dial(self, destination: str, *, timeout: float) -> CallLeg:
        self.dialled.append(destination)
        if self.refuse:
            raise self.refuse
        while self.pick_up is None:
            await asyncio.sleep(0.01)
        return self.pick_up


@pytest.fixture
def said(monkeypatch) -> list[str]:
    """Replaces speech recognition: each utterance is the next line here."""
    lines: list[str] = []

    async def transcribe(pcm, language):
        await asyncio.sleep(0.02)
        return lines.pop(0) if lines else ""

    monkeypatch.setattr(live_call, "transcribe", transcribe)
    return lines


@pytest.fixture
def voice(monkeypatch, tmp_path):
    """Replaces TTS: every line becomes a tone, 25 ms per character."""
    state = {"n": 0, "delay": 0.0, "spoken": []}

    async def generate(agent, text, db, *, source, instruct=None, language=None):
        state["n"] += 1
        gen_id, path = f"gen-{state['n']}", tmp_path / f"{state['n']}.wav"
        state["spoken"].append(text)
        with wave.open(str(path), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(8000)
            w.writeframes(tone(600, 0.025 * len(text)))
        row = Generation(id=gen_id, profile_id=agent.profile_id, text=text, audio_path=str(path), source=source)
        row.status = "generating" if state["delay"] else "completed"
        db.add(row)
        db.commit()
        if state["delay"]:

            async def finish():
                await asyncio.sleep(delay)
                later = next(live_call.get_db())
                later.query(Generation).filter(Generation.id == gen_id).update({"status": "completed"})
                later.commit()

            delay = state["delay"]
            state["task"] = asyncio.create_task(finish())
        return gen_id

    monkeypatch.setattr(core, "_generate", generate)
    monkeypatch.setattr(live_call.config, "resolve_storage_path", lambda stored: stored)
    return state


@pytest.fixture
def line(db, said, voice, fake_llm, monkeypatch):
    """A connected phone line with a support agent that answers it."""
    monkeypatch.setattr(live_call, "GREETING_WAIT_S", 0.15)
    monkeypatch.setattr(phone_lines, "_make_driver", lambda row, on_incoming: Exchange(on_incoming))
    row = PhoneLine(id="line-1", name="Office", kind="sip", secret="x", max_calls=2, fallback_destination="800")
    row.config = {"server": "pbx", "username": "a", "country_code": "44"}
    db.add(row)
    db.commit()
    agent = core.create_agent(
        _agent_payload(
            name="Front desk",
            mode="customer_service",
            provider="line",
            phone_line_id="line-1",
            transfer_number="300",
            disclosure="AI here.",
            greeting="Hello.",
            fast_first_audio=False,
            tools_enabled=False,
        ),
        db,
    )
    agent.status, row.inbound_agent_id = "active", agent.id
    db.commit()
    yield row
    phone_lines._lines.clear()


@contextlib.asynccontextmanager
async def open_line():
    await phone_lines.restart("line-1")
    running = phone_lines._lines["line-1"]
    try:
        yield running, running.driver
    finally:
        await phone_lines.stop_all()
        # Summaries are written after the caller has gone.
        while core._wrap_ups:
            await asyncio.gather(*core._wrap_ups, return_exceptions=True)


async def ring(exchange: Exchange, phone: Phone, **who) -> Ringing:
    call = Ringing(phone, **who)
    await exchange.on_incoming(call)
    await until(lambda: call.answered or call.rejected)
    return call


def the_call(db) -> Call:
    db.expire_all()
    return db.query(Call).order_by(Call.started_at.desc()).first()


def turns(db, role: str) -> list[str]:
    return [t.text for t in core.get_turns(the_call(db).id, db) if t.role == role]


# ── Taking calls ───────────────────────────────────────────────────────


def test_answers_replies_and_notices_the_hang_up(db, line, said, voice, fake_llm):
    fake_llm.replies = ["We open at nine."]

    async def go():
        async with open_line() as (running, exchange):
            phone = Phone(said)
            await ring(exchange, phone, name="Jane Doe")
            await until(lambda: phone.heard_ms() > 300 and not phone.talking)
            phone.say("What time do you open?")
            await until(lambda: "We open at nine." in voice["spoken"])
            before = phone.heard_ms()
            await until(lambda: phone.heard_ms() - before > 300)
            phone.mark_closed("the other side hung up")
            await until(lambda: not running.calls)

    asyncio.run(go())
    call = the_call(db)
    assert (call.status, call.outcome, call.direction) == ("completed", "unresolved", "inbound")
    assert turns(db, "customer") == ["What time do you open?"]
    assert "AI here." in turns(db, "agent")[0]
    assert db.query(Contact).one().name == "Jane Doe"


def test_the_disclosure_cannot_be_talked_over(db, line, said, voice):
    async def go():
        async with open_line() as (_running, exchange):
            line_agent = core.get_agent(line.inbound_agent_id, db)
            line_agent.disclosure = "I am an automated AI assistant and this call is recorded."
            db.commit()
            phone = Phone(said)
            await ring(exchange, phone)
            await until(lambda: phone.talking)
            phone.say("Hello? Hello?", 0.6)
            spoke = len(phone.heard)
            await asyncio.sleep(0.8)
            quiet = [f for f in phone.heard[spoke : spoke + 35] if level_db(f) < -40]
            assert len(quiet) < 5

    asyncio.run(go())


def test_caller_can_interrupt(db, line, said, voice, fake_llm):
    long_answer = "This is a very long answer that goes on and on. " * 5
    fake_llm.replies = [long_answer.strip(), "Saturday, nine to five."]

    async def go():
        async with open_line() as (_running, exchange):
            phone = Phone(said)
            await ring(exchange, phone)
            await until(lambda: phone.heard_ms() > 300 and not phone.talking)
            phone.say("When are you open?")
            await until(lambda: phone.talking)
            await asyncio.sleep(0.5)
            phone.say("No, on Saturday.", 0.7)
            await until(lambda: not phone.talking, 1.0)  # stops while they are still speaking
            await until(lambda: "Saturday, nine to five." in voice["spoken"])
            await until(lambda: phone.talking)

    asyncio.run(go())
    said_by_agent = [t for t in core.get_turns(the_call(db).id, db) if t.role == "agent"]
    assert [bool(t.interrupted) for t in said_by_agent] == [False, True, False]


def test_interrupting_before_the_answer_is_even_audible(db, line, said, voice, fake_llm):
    fake_llm.replies = ["Your refund takes five days.", "Yes, Saturday too."]

    async def go():
        async with open_line() as (_running, exchange):
            phone = Phone(said)
            await ring(exchange, phone)
            await until(lambda: phone.heard_ms() > 300 and not phone.talking)
            voice["delay"] = 6.0
            phone.say("How long do refunds take?")
            await until(lambda: "Your refund takes five days." in voice["spoken"])
            voice["delay"] = 0.0
            phone.say("Actually, are you open on Saturday?")
            await until(lambda: "Yes, Saturday too." in voice["spoken"])
            before = phone.heard_ms()
            await asyncio.sleep(2)
            assert 350 < phone.heard_ms() - before < 600, "the second answer doesn't wait for the first"

    asyncio.run(go())
    said_by_agent = [t for t in core.get_turns(the_call(db).id, db) if t.role == "agent"]
    assert [bool(t.interrupted) for t in said_by_agent] == [False, True, False]


def test_filler_covers_slow_recognition(db, line, said, voice, fake_llm, monkeypatch, tmp_path):
    """The "one moment" starts while the words are still being worked out."""
    monkeypatch.setattr(live_call, "FILLER_AFTER_S", 0.2)
    quick = live_call.transcribe

    async def slow(pcm, language):
        await asyncio.sleep(0.5)
        return await quick(pcm, language)

    monkeypatch.setattr(live_call, "transcribe", slow)
    with wave.open(str(tmp_path / "filler.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(8000)
        w.writeframes(tone(900, 1.0))
    agent = core.get_agent(line.inbound_agent_id, db)
    db.add(
        Generation(
            id="filler", profile_id=agent.profile_id, text="One moment.", audio_path=str(tmp_path / "filler.wav")
        )
    )
    agent.filler_audio = {"One moment.": "filler"}
    db.commit()
    fake_llm.replies = ["We open at nine."]

    async def go():
        async with open_line() as (_running, exchange):
            phone = Phone(said)
            await ring(exchange, phone)
            await until(lambda: phone.heard_ms() > 300 and not phone.talking)
            before = phone.heard_ms()
            phone.say("What time do you open?")
            await until(lambda: "We open at nine." in voice["spoken"])
            await until(lambda: phone.heard_ms() - before > 1350)  # all of the filler, then the answer

    asyncio.run(go())
    said_by_agent = [t for t in core.get_turns(the_call(db).id, db) if t.role == "agent"]
    assert [bool(t.interrupted) for t in said_by_agent] == [False, False]


def test_uh_huh_does_not_interrupt(db, line, said, voice, fake_llm):
    answer = "First unplug the router, then wait ten seconds, then plug it in and wait for the light."
    fake_llm.replies = [answer]

    async def go():
        async with open_line() as (_running, exchange):
            phone = Phone(said)
            await ring(exchange, phone)
            await until(lambda: phone.heard_ms() > 300 and not phone.talking)
            before = phone.heard_ms()
            phone.say("My internet is down.")
            await until(lambda: phone.talking)
            phone.say("uh-huh", 0.35)
            await asyncio.sleep(3.6)
            assert abs(phone.heard_ms() - before - 25 * len(answer)) < 150, "the whole answer was heard"

    asyncio.run(go())
    assert turns(db, "customer") == ["My internet is down."]


def test_asking_for_a_person_transfers_the_call(db, line, said, voice):
    async def go():
        async with open_line() as (running, exchange):
            phone = Phone(said)
            await ring(exchange, phone)
            await until(lambda: phone.heard_ms() > 300 and not phone.talking)
            phone.say("Can I speak to a real person please?")
            await until(lambda: not running.calls, 10)
            assert phone.transferred == ["300"]
            assert phone.close_reason == "transferred"

    asyncio.run(go())
    assert the_call(db).outcome == "handoff"
    assert "transfer_failed" not in (the_call(db).flags or [])


def test_failed_transfer_is_explained_to_the_caller(db, line, said, voice):
    async def go():
        async with open_line() as (running, exchange):
            phone = Phone(said)
            phone.refuse_transfer = True
            await ring(exchange, phone)
            await until(lambda: phone.heard_ms() > 300 and not phone.talking)
            phone.say("Can I speak to a real person please?")
            await until(lambda: not running.calls, 12)
            assert phone.transferred == ["300"]
            assert phone.hung_up

    asyncio.run(go())
    assert voice["spoken"][-1] == live_call.prompts.handoff_closing(None)
    assert "transfer_failed" in the_call(db).flags


def test_opting_out_ends_the_call_and_blocks_the_number(db, line, said, voice):
    async def go():
        async with open_line() as (running, exchange):
            phone = Phone(said)
            await ring(exchange, phone)
            await until(lambda: phone.heard_ms() > 300 and not phone.talking)
            phone.say("Take me off your list and never call me again.")
            await until(lambda: not running.calls, 10)
            assert phone.hung_up

    asyncio.run(go())
    assert the_call(db).outcome == "opt_out"
    assert core.is_blocked("+447700900001", db)

    async def try_again():
        async with open_line():
            agent = core.get_agent(line.inbound_agent_id, db)
            with pytest.raises(runner.NotAllowedError):
                await runner.place_call(agent, _contact(db, agent, phone="07700900001"), db)

    asyncio.run(try_again())  # the same number, written the local way


def test_a_silent_caller_is_asked_twice_then_let_go(db, line, said, voice, monkeypatch):
    monkeypatch.setattr(live_call, "SILENCE_PROMPT_S", 0.3)
    monkeypatch.setattr(live_call.prompts, "still_there_prompt", lambda: "Still there?")
    monkeypatch.setattr(live_call.prompts, "silence_closing", lambda: "Goodbye.")

    async def go():
        async with open_line() as (running, exchange):
            await ring(exchange, Phone(said))
            await until(lambda: not running.calls, 14)

    asyncio.run(go())
    assert voice["spoken"].count("Still there?") == 2
    assert voice["spoken"][-1] == "Goodbye."
    assert the_call(db).outcome == "no_answer"


def test_our_own_failure_is_apologised_for(db, line, said, voice, monkeypatch):
    async def broken(*args, **kwargs):
        raise RuntimeError("model crashed")

    async def go():
        async with open_line() as (running, exchange):
            phone = Phone(said)
            await ring(exchange, phone)
            await until(lambda: phone.heard_ms() > 300 and not phone.talking)
            monkeypatch.setattr(core, "handle_customer_turn", broken)
            phone.say("Hello, I have a question.")
            await until(lambda: not running.calls, 10)
            assert phone.hung_up

    asyncio.run(go())
    assert the_call(db).outcome == "error"
    assert voice["spoken"][-1] == live_call.prompts.trouble_closing()


def test_supervisor_can_end_a_live_call(db, line, said, voice):
    async def go():
        async with open_line() as (running, exchange):
            phone = Phone(said)
            await ring(exchange, phone)
            await until(lambda: the_call(db).id in live_call.active)
            await telephony.get_provider("line").hangup(the_call(db).id)
            await until(lambda: not running.calls)
            assert phone.hung_up

    asyncio.run(go())
    assert the_call(db).status == "completed"


# ── Calls we don't take ────────────────────────────────────────────────


def test_no_agent_or_no_free_line_sends_the_caller_on(db, line, said, voice):
    async def go():
        async with open_line() as (_running, exchange):
            for _ in range(2):
                assert (await ring(exchange, Phone(said))).answered
            third = await ring(exchange, Phone(said))
            assert third.rejected == ["800"]
        core.get_agent(line.inbound_agent_id, db).status = "paused"
        db.commit()
        async with open_line() as (_running, exchange):
            assert (await ring(exchange, Phone(said))).rejected == ["800"]

    asyncio.run(go())


def test_caller_gives_up_while_the_greeting_is_prepared(db, line, said, voice):
    async def go():
        async with open_line() as (running, exchange):
            voice["delay"] = 2.0
            call = Ringing(Phone(said))
            await exchange.on_incoming(call)
            await until(lambda: voice["spoken"])
            call.gone.set()
            await until(lambda: not running.calls)
            assert not call.answered

    asyncio.run(go())
    assert the_call(db).outcome == "no_answer"


@pytest.mark.parametrize(
    ("number", "stored"),
    [
        ("+447700900001", "+447700900001"),
        ("07700900001", "+447700900001"),
        ("447700900001", "+447700900001"),
        ("101", "101"),
        (None, core.WITHHELD_PHONE),
        ("anonymous", core.WITHHELD_PHONE),
    ],
)
def test_callers_are_recognised(db, line, said, voice, number, stored):
    async def go():
        async with open_line() as (_running, exchange):
            for _ in range(2):
                await ring(exchange, Phone(said), number=number)

    asyncio.run(go())
    found = [c.phone for c in db.query(Contact)]
    # Two hidden callers may be two people, so they are never merged.
    assert found == [stored] * (2 if stored == core.WITHHELD_PHONE else 1)


# ── Making calls ───────────────────────────────────────────────────────


@pytest.fixture
def sales(db, line):
    row = core.create_agent(
        _agent_payload(
            provider="line",
            phone_line_id="line-1",
            disclosure="AI here.",
            fast_first_audio=False,
            tools_enabled=False,
        ),
        db,
    )
    row.status = "active"
    db.commit()
    return row


def test_rings_waits_for_hello_and_introduces_itself(db, sales, said, voice, fake_llm):
    fake_llm.replies = ["Shall I book it?"]

    async def go():
        async with open_line() as (running, exchange):
            await runner.place_call(sales, _contact(db, sales, phone="07700 900123"), db)
            await until(lambda: exchange.dialled)
            phone = Phone(said)
            exchange.pick_up = phone
            phone.say(None, 0.3)  # "Hello?"
            await asyncio.sleep(0.5)
            assert phone.heard_ms() == 0, "lets them finish saying hello"
            await until(lambda: phone.heard_ms() > 300 and not phone.talking, 12)
            phone.say("Yes, tell me more.")
            await until(lambda: "Shall I book it?" in voice["spoken"])
            phone.mark_closed("the other side hung up")
            await until(lambda: not running.calls)
            assert exchange.dialled == ["+447700900123"]

    asyncio.run(go())
    assert turns(db, "customer") == ["Yes, tell me more."]


def test_voicemail_is_recognised_and_left_alone(db, sales, said, voice):
    async def go():
        async with open_line() as (running, exchange):
            await runner.place_call(sales, _contact(db, sales), db)
            exchange.pick_up = phone = Phone(said)
            phone.say("You have reached the voicemail of Jane. Please leave a message after the tone.", 2.2)
            await until(lambda: not running.calls, 10)
            assert phone.heard_ms() == 0

    asyncio.run(go())
    assert the_call(db).outcome == "voicemail"
    opening = next(t for t in core.get_turns(the_call(db).id, db) if t.role == "agent")
    assert opening.interrupted, "nobody heard it, so the transcript doesn't claim they did"


@pytest.mark.parametrize(
    ("refusal", "outcome"),
    [
        (DialError("Busy"), "no_answer"),
        (DialError("No such number", outcome="error"), "error"),
        (OSError("x"), "error"),
    ],
)
def test_unanswered_calls_are_recorded(db, sales, said, voice, refusal, outcome):
    async def go():
        async with open_line() as (running, exchange):
            exchange.refuse = refusal
            await runner.place_call(sales, _contact(db, sales), db)
            await until(lambda: not running.calls)

    asyncio.run(go())
    assert (the_call(db).status in ("completed", "failed"), the_call(db).outcome) == (True, outcome)


def test_a_ringing_call_can_be_stopped(db, sales, said, voice):
    async def go():
        async with open_line() as (running, exchange):
            result = await runner.place_call(sales, _contact(db, sales), db)
            await until(lambda: exchange.dialled)
            await telephony.get_provider("line").hangup(result.call.id)
            await until(lambda: not running.calls)

    asyncio.run(go())
    assert the_call(db).status != "in_progress"


def test_never_more_calls_than_lines(db, sales, said, voice):
    async def go():
        async with open_line() as (_running, exchange):
            for n in range(2):
                await runner.place_call(sales, _contact(db, sales, phone=f"+44770090010{n}"), db)
            with pytest.raises(telephony.ProviderError, match="in use"):
                await runner.place_call(sales, _contact(db, sales, phone="+447700900109"), db)
            await until(lambda: len(exchange.dialled) == 2)
            running = phone_lines._lines["line-1"]
            running.driver.state, running.driver.detail = "error", "wrong password"
            with pytest.raises(telephony.ProviderError, match="wrong password"):
                await runner.place_call(sales, _contact(db, sales, phone="+447700900109"), db)

    asyncio.run(go())


def test_calls_cut_off_by_a_crash_are_closed_at_start(db, sales, said, voice):
    contact = _contact(db, sales)
    contact.status = "calling"
    db.add(Call(id="old", agent_id=sales.id, contact_id=contact.id, provider="line", direction="outbound"))
    db.commit()

    async def go():
        await phone_lines.start_all()
        await phone_lines.stop_all()

    asyncio.run(go())
    db.refresh(contact)
    assert (the_call(db).status, contact.status) == ("failed", "new")


# ── Settings and numbers ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("phone", "config", "dialled"),
    [
        ("+447700900001", {}, "+447700900001"),
        ("+447700900001", {"dial_format": "digits", "dial_prefix": "9"}, "9447700900001"),
        ("+447700900001", {"dial_format": "double_zero"}, "00447700900001"),
        ("07700900001", {"country_code": "44"}, "+447700900001"),
        ("07700900001", {"country_code": "44", "dial_format": "as_is"}, "07700900001"),
        ("300", {"dial_prefix": "9"}, "300"),
    ],
)
def test_numbers_are_dialled_the_way_the_phone_system_wants(phone, config, dialled):
    assert phone_lines.dial_string(phone, models.PhoneLineConfig(**config)) == dialled


@pytest.mark.parametrize("bad", ["", "300@evil", "3 0;x", "é", "1\n2x@y"])
def test_transfer_destinations_are_checked(bad):
    with pytest.raises(ValueError, match="dialled"):
        phone_lines.check_destination(bad)


def test_two_agents_cannot_answer_one_line(db, line):
    second = core.create_agent(
        _agent_payload(name="Second", mode="support", provider="line", phone_line_id="line-1"), db
    )
    with pytest.raises(ValueError, match="Front desk"):
        phone_lines.claim_inbound(second, db)


def test_generated_speech_is_not_clipped():
    assert np.abs(np.frombuffer(tone(600, 0.1), dtype="<i2")).max() < 32000
