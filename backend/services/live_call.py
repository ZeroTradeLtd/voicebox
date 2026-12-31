"""The live phone conversation: listen, think, speak, all at once.

A :class:`LiveCall` joins a :class:`~.phone_leg.CallLeg` (audio in and out)
to the agent core in :mod:`voice_agent`. Three loops run side by side:

- **listen** watches the caller's audio, notices when they start and stop
  talking, and pauses the agent the moment they talk over it;
- **think** turns each utterance into text (Whisper) and gives it to
  ``voice_agent.handle_customer_turn``;
- **speak** plays whatever the call's event bus announces: replies, the
  "let me check" line before a tool runs, a supervisor's typed words and
  the closing line, after which it hangs up or transfers.

Because *speak* is driven by the event bus, the live console and take-over
features work on phone calls exactly as they do in the app.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import random
import re
import tempfile
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from sqlalchemy.orm import Session

from .. import config, models
from ..database import Generation, VoiceAgent, get_db
from . import voice_agent as core, voice_agent_events as events, voice_agent_prompts as prompts
from .call_audio import SpeechEnd, SpeechStart, TurnDetector, load_for_phone, pcm_to_wav
from .phone_leg import CallLeg

logger = logging.getLogger(__name__)

# How long to let the person who picked up say "hello" before we speak.
GREETING_WAIT_S = 1.2
# A greeting longer than this is checked for being a voicemail announcement.
LONG_GREETING_MS = 1800
GREETING_MAX_S = 20.0
# Cover the thinking time with a filler phrase if nothing is ready by then.
FILLER_AFTER_S = 1.1
# Silence from the caller before asking if they're there, then giving up.
SILENCE_PROMPT_S = 9.0
MAX_CALL_S = 45 * 60
TTS_TIMEOUT_S = 45.0
MIN_SPEECH_MS = 140

# Said while the agent is talking, these mean "go on", not "stop".
_BACKCHANNEL = re.compile(
    r"^(mm+|mhm+|mm[- ]?hmm+|uh[- ]?huh|hmm+|yeah|yep|yes|ok(ay)?|right|sure|got it|i see|alright)"
    r"([\s,.!]+(mm+|mhm+|uh[- ]?huh|yeah|yep|yes|ok(ay)?|right|sure|got it|i see|alright))*[\s,.!]*$",
    re.IGNORECASE,
)
# Picking up the phone, not a request.
_GREETING = re.compile(
    r"^(hi|hello|hey|hiya|good (morning|afternoon|evening))([\s,.!?]+(hi|hello|hey|there))*[\s,.!?]*$", re.IGNORECASE
)
# What Whisper writes when it hears noise rather than words.
_NOISE_TEXT = re.compile(
    r"^(\W*|you|bye|\[.*\]|\(.*\)|♪.*|thanks? (you )?(so much )?for watching.*|please subscribe.*|subtitles? by .*)$",
    re.IGNORECASE,
)

active: dict[str, LiveCall] = {}


async def transcribe(pcm: bytes, language: str | None) -> str:
    """Whisper over a chunk of phone audio. Tests replace this."""
    from . import transcribe as stt  # lazy: heavy import chain

    whisper = stt.get_whisper_model()
    size = whisper.model_size
    if not whisper.is_loaded() and not whisper._is_model_cached(size):
        raise RuntimeError(f"Whisper '{size}' is not downloaded. Open Voicebox → Settings → Models to download it.")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(pcm_to_wav(pcm))
        path = Path(tmp.name)
    try:
        return (await whisper.transcribe(str(path), None if language in (None, "", "auto") else language, size)).strip()
    finally:
        path.unlink(missing_ok=True)


async def _models_for(agent: VoiceAgent, db: Session) -> list[tuple[str, Callable[[], bool], Callable[[], Awaitable]]]:
    """The three models a call needs: (name, is it downloaded?, load it)."""
    from ..backends import engine_has_model_sizes, get_tts_backend_for_engine, load_engine_model
    from ..routes.generations import _resolve_generation_engine
    from . import llm as llm_service, profiles, transcribe as stt

    whisper, llm = stt.get_whisper_model(), llm_service.get_llm_model()
    stt_size, llm_size = whisper.model_size, agent.llm_model_size or llm.model_size
    profile = await profiles.get_profile(agent.profile_id, db)
    if profile is None:
        raise ValueError("This agent's voice profile no longer exists.")
    wanted = models.GenerationRequest(profile_id=agent.profile_id, text="-", engine=agent.engine, model_size=None)
    engine = _resolve_generation_engine(wanted, profile)
    voice = get_tts_backend_for_engine(engine)
    sized = engine_has_model_sizes(engine) or engine == "tada"
    # The size generate_speech falls back to when none is asked for.
    voice_size = "1.7B" if sized else "default"
    return [
        (f"Whisper {stt_size}", lambda: whisper._is_model_cached(stt_size), lambda: whisper.load_model(stt_size)),
        (f"Qwen3 {llm_size}", lambda: llm._is_model_cached(llm_size), lambda: llm.load_model(llm_size)),
        (
            f"the {engine} voice",
            lambda: voice._is_model_cached(voice_size) if sized else voice._is_model_cached(),
            lambda: load_engine_model(engine, voice_size),
        ),
    ]


async def missing_models(agent: VoiceAgent, db: Session) -> list[str]:
    """Models that must be downloaded before this agent can hold a call."""
    return [name for name, downloaded, _ in await _models_for(agent, db) if not downloaded()]


async def load_models(agent: VoiceAgent, db: Session) -> None:
    """Load everything now, so the first caller doesn't wait for it in silence."""
    for name, downloaded, load in await _models_for(agent, db):
        if downloaded():
            await load()
        else:
            logger.warning("%s is not downloaded; calls for '%s' will fail", name, agent.name)


def is_noise(text: str) -> bool:
    return bool(_NOISE_TEXT.match(text.strip()))


async def wait_for_audio(generation_id: str, *, timeout: float = TTS_TIMEOUT_S) -> bytes | None:
    """Phone-ready audio of a queued TTS generation, or None if it failed."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        db = next(get_db())
        try:
            row = db.query(Generation).filter(Generation.id == generation_id).first()
            status, stored = (row.status, row.audio_path) if row is not None else ("failed", None)
        finally:
            db.close()
        if status == "completed" and stored:
            path = config.resolve_storage_path(stored)
            if path is None or not Path(path).is_file():
                return None
            return await asyncio.to_thread(load_for_phone, path)
        if status == "failed":
            return None
        await asyncio.sleep(0.05)
    logger.warning("Speech %s was not ready in %.0f s", generation_id, timeout)
    return None


class LiveCall:
    def __init__(
        self,
        call_id: str,
        leg: CallLeg,
        *,
        opening_ids: list[str],
        opening_turn_id: str | None = None,
        language: str | None = None,
        outbound: bool = False,
        transfer_to: str | None = None,
        fillers: dict[str, str] | None = None,
    ) -> None:
        self.call_id = call_id
        self.leg = leg
        self.language = language
        self.outbound = outbound
        self.transfer_to = transfer_to
        self._opening_ids = opening_ids
        self._opening_turn_id = opening_turn_id
        self._filler_ids = list((fillers or {}).values())
        self._last_filler: str | None = None
        self._detector = TurnDetector()
        self._heard: asyncio.Queue[SpeechEnd] = asyncio.Queue()
        self._caller_started = asyncio.Event()
        self._events = events.subscribe(call_id)
        self._epoch = 0  # bumped when the caller interrupts; stale speech checks it
        self._playing_turn: str | None = None
        self._voicing = False  # a reply is on its way, though perhaps not audible yet
        self._filling = False  # all that is queued is a "one moment"
        self._awaited: asyncio.Task | None = None  # the piece of it being generated
        self._thinking = False
        self._closing = False
        self._protected = False  # the disclosure is playing: don't let it be cut off
        self._sorting = False  # an utterance is being transcribed, before we know if it matters
        self._turns = 0
        self._quiet_since = time.monotonic()
        self._silence_prompts = 0
        self._over = asyncio.Event()

    async def run(self) -> None:
        """Hold the conversation until either side ends it."""
        active[self.call_id] = self
        started = time.monotonic()
        tasks = [asyncio.create_task(self._listen(), name=f"live-listen:{self.call_id}")]
        try:
            await self._greet()
            for loop in (self._think, self._speak, self._watch_silence):
                tasks.append(asyncio.create_task(loop(), name=f"live{loop.__name__}:{self.call_id}"))
            waits = [asyncio.create_task(self.leg.closed.wait()), asyncio.create_task(self._over.wait())]
            tasks += waits
            await asyncio.wait([*waits, *tasks[:4]], timeout=MAX_CALL_S, return_when=asyncio.FIRST_COMPLETED)
            for task in tasks[:4]:
                if task.done() and not task.cancelled() and task.exception() is not None:
                    logger.error("Live call %s broke", self.call_id, exc_info=task.exception())
                    await self._apologise()
                    break
        finally:
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            events.unsubscribe(self.call_id, self._events)
            active.pop(self.call_id, None)
            await self.leg.hangup()
            await self._record_end()
            logger.info(
                "Live call %s over after %.0f s (%s)", self.call_id, time.monotonic() - started, self.leg.close_reason
            )

    async def stop(self) -> None:
        """End the call from our side (operator pressed "end", shutdown)."""
        self._over.set()
        await self.leg.hangup()

    # ── Opening ────────────────────────────────────────────────────────

    async def _greet(self) -> None:
        """Say the opening line. On outbound calls let the other person say
        hello first, and find out whether it is a person at all."""
        if self.outbound and not self.leg.closed.is_set():
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._caller_started.wait(), GREETING_WAIT_S)
            if self._caller_started.is_set():
                heard = None
                with contextlib.suppress(TimeoutError):
                    heard = await asyncio.wait_for(self._heard.get(), GREETING_MAX_S)
                if heard is not None and heard.speech_ms >= LONG_GREETING_MS and await self._is_voicemail(heard):
                    return
        await self._play_opening()

    async def _play_opening(self) -> None:
        self._protected = True
        try:
            for generation_id in self._opening_ids[:1]:
                self.leg.play(await wait_for_audio(generation_id) or b"")
            hook = [asyncio.create_task(wait_for_audio(g)) for g in self._opening_ids[1:]]
            await self.leg.drained()
        finally:
            self._protected = False
        self._playing_turn = self._opening_turn_id
        for audio in hook:
            if self._newer_speech():
                self.leg.pause()
            self.leg.play(await audio or b"")
        self._quiet_since = time.monotonic()

    def _newer_speech(self) -> bool:
        """The caller has said something the agent hasn't dealt with yet."""
        return self._detector.speaking or self._sorting or not self._heard.empty()

    async def _is_voicemail(self, heard: SpeechEnd) -> bool:
        try:
            text = await transcribe(heard.audio, self.language)
        except Exception:
            logger.exception("Could not check the greeting on call %s", self.call_id)
            return False
        if not prompts.detect_voicemail(text):
            return False
        # The core records it, leaves the configured message or none, and
        # closes the call; the speak loop then plays the result. The opening
        # was never said, so the transcript must not claim it was.
        await self._not_said(self._opening_turn_id)
        await self._take_turn(text, None)
        return True

    # ── Listen ─────────────────────────────────────────────────────────

    async def _listen(self) -> None:
        while (frame := await self.leg.read()) is not None:
            speaking = self.leg.speaking
            event = self._detector.feed(frame, agent_speaking=speaking)
            if isinstance(event, SpeechStart):
                self._caller_started.set()
                self._quiet_since = time.monotonic()
                if self.leg.queued_ms and not (self._closing or self._protected):
                    self.leg.pause()
            elif isinstance(event, SpeechEnd):
                self._quiet_since = time.monotonic()
                if event.speech_ms >= MIN_SPEECH_MS:
                    self._heard.put_nowait(event)
                elif self.leg.paused:
                    self.leg.resume()

    # ── Think ──────────────────────────────────────────────────────────

    async def _think(self) -> None:
        while True:
            batch = [await self._heard.get()]
            while not self._heard.empty():
                batch.append(self._heard.get_nowait())
            if self._closing:
                continue
            self._thinking = self._sorting = True
            filler = asyncio.create_task(self._fill_gap())
            try:
                t0 = time.perf_counter()
                texts = [await transcribe(h.audio, self.language) for h in batch]
                stt_ms = int((time.perf_counter() - t0) * 1000)
                text = " ".join(t for t in texts if t and not is_noise(t)).strip()
                cut_off = self._voicing or (self.leg.paused and self.leg.queued_ms > 0)
                go_on = cut_off and (
                    ((self._voicing or self.leg.queued_ms > 1500) and _BACKCHANNEL.match(text))
                    or (self._turns == 0 and _GREETING.match(text))
                )
                if not text or go_on:
                    # A cough, or "uh-huh": carry on where we left off.
                    if not self._detector.speaking:
                        self.leg.resume()
                    continue
                self._silence_prompts = 0
                self._turns += 1
                await self._interrupt()
                self._sorting = False
                await self._take_turn(text, stt_ms)
            finally:
                self._thinking = self._sorting = False
                self._quiet_since = time.monotonic()
                filler.cancel()

    async def _take_turn(self, text: str, stt_ms: int | None) -> None:
        db = next(get_db())
        try:
            call = core.get_call(self.call_id, db)
            if call is None or call.status != "in_progress":
                self._over.set()
                return
            await core.handle_customer_turn(call, text, db, stt_ms=stt_ms)
        finally:
            db.close()

    async def _interrupt(self) -> None:
        """Drop whatever the agent was saying or about to say."""
        # Our own "one moment" covers this very utterance; nothing was cut off.
        only_filler = self._filling and not self._voicing
        audible = self._voicing or self.leg.queued_ms or self.leg.paused
        playing = self._playing_turn if audible and not only_filler else None
        stale: list[str] = []
        keep = []
        while not self._events.empty():
            event = self._events.get_nowait()
            if event["kind"] == "agent_turn" and not event.get("ended"):
                stale.append(event["turn_id"])
            else:
                keep.append(event)
        for event in keep:
            self._events.put_nowait(event)
        self._epoch += 1
        if not only_filler or self.leg.paused:
            self.leg.clear()
        if self._awaited is not None:
            self._awaited.cancel()  # the next answer must not queue behind this one
        for turn_id in filter(None, [playing, *stale]):
            await self._not_said(turn_id)

    async def _not_said(self, turn_id: str | None) -> None:
        """Mark a turn as cut off in the transcript."""
        db = next(get_db())
        try:
            call = core.get_call(self.call_id, db)
            if call is not None and turn_id:
                await core.interrupt(call, db, turn_id=turn_id)
        finally:
            db.close()

    async def _fill_gap(self) -> None:
        """ "One moment…" if the answer is taking long enough to feel broken."""
        await asyncio.sleep(FILLER_AFTER_S)
        choices = [f for f in self._filler_ids if f != self._last_filler] or self._filler_ids
        if not choices or self.leg.queued_ms or self._detector.speaking or self._closing:
            return
        self._last_filler = random.choice(choices)
        audio = await wait_for_audio(self._last_filler, timeout=0.05)
        if audio and self._thinking and not self.leg.queued_ms and not self._detector.speaking:
            self._filling = True
            self.leg.play(audio)

    # ── Speak ──────────────────────────────────────────────────────────

    async def _speak(self) -> None:
        while True:
            event = await self._events.get()
            if event["kind"] == "ended":
                # Ended without a closing line of ours: the operator did it.
                if not self._closing:
                    self._over.set()
                    return
            elif event["kind"] == "agent_turn":
                self._closing = bool(event.get("ended"))
                if self._closing:
                    self.leg.resume()
                await self._play_ids(event.get("generation_ids") or [], event["turn_id"])
                if self._closing:
                    await self._finish(event.get("outcome"))
                    return

    async def _play_ids(self, generation_ids: list[str], turn_id: str | None) -> None:
        """Play a turn's pieces as each becomes ready, until interrupted."""
        epoch = self._epoch
        self._playing_turn = turn_id
        self._voicing, self._filling = True, False
        try:
            for generation_id in generation_ids:
                self._awaited = asyncio.create_task(wait_for_audio(generation_id))
                try:
                    audio = await self._awaited
                except asyncio.CancelledError:
                    if self._epoch != epoch:
                        return
                    raise
                if self._epoch != epoch or self.leg.closed.is_set():
                    return
                if self._newer_speech() and not self._closing:
                    self.leg.pause()  # they said more while we prepared this
                if audio:
                    self.leg.play(audio)
        finally:
            self._voicing, self._awaited = False, None
        self._quiet_since = time.monotonic()

    async def _finish(self, outcome: str | None) -> None:
        """The closing line is queued: let it play, then transfer or hang up."""
        await self.leg.drained()
        await asyncio.sleep(0.4)
        if outcome == "handoff" and self.transfer_to and not self.leg.closed.is_set():
            try:
                await self.leg.transfer(self.transfer_to)
            except Exception as exc:
                logger.warning("Transfer of call %s to %s failed: %s", self.call_id, self.transfer_to, exc)
                self._flag("transfer_failed")
                await self._say_last(prompts.handoff_closing(None))
        self._over.set()

    # ── Housekeeping ───────────────────────────────────────────────────

    async def _watch_silence(self) -> None:
        while True:
            await asyncio.sleep(0.5)
            ours = self._thinking or self._voicing or self.leg.speaking or self.leg.queued_ms
            if ours or self._detector.speaking or self._closing:
                self._quiet_since = time.monotonic()
                continue
            if time.monotonic() - self._quiet_since < SILENCE_PROMPT_S:
                continue
            db = next(get_db())
            try:
                call = core.get_call(self.call_id, db)
                if call is None or call.status != "in_progress":
                    self._over.set()
                    return
                if call.ai_paused:  # a supervisor is handling it
                    self._quiet_since = time.monotonic()
                    continue
                self._silence_prompts += 1
                if self._silence_prompts <= 2:
                    await core.operator_say(call, prompts.still_there_prompt(), db, source="system")
                    self._quiet_since = time.monotonic() + 3
                    continue
                self._closing = True
                await core.end_call(call, self._quiet_outcome(call, db), db)
            finally:
                db.close()
            await self._say_last(prompts.silence_closing())
            self._over.set()
            return

    async def _say_last(self, text: str) -> None:
        """Speak after the call is already closed in the books."""
        db = next(get_db())
        try:
            call = core.get_call(self.call_id, db)
            agent = core.get_agent(call.agent_id, db) if call is not None else None
            ids = await core._voice(agent, call, text, db, language=self.language) if agent is not None else []
        finally:
            db.close()
        for generation_id in ids:
            self.leg.play(await wait_for_audio(generation_id, timeout=15) or b"")
        await self.leg.drained()
        await asyncio.sleep(0.4)

    async def _apologise(self) -> None:
        """Something of ours failed mid-call: say so, don't just go dead."""
        self._closing = True
        self.leg.clear()
        db = next(get_db())
        try:
            call = core.get_call(self.call_id, db)
            if call is not None and call.status == "in_progress":
                await core.end_call(call, "error", db, summary="The agent had a technical problem during this call.")
        finally:
            db.close()
        if not self.leg.closed.is_set():
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._say_last(prompts.trouble_closing()), 25)

    def _flag(self, flag: str) -> None:
        db = next(get_db())
        try:
            call = core.get_call(self.call_id, db)
            if call is not None:
                core._add_flag(call, flag)
                db.commit()
        finally:
            db.close()

    @staticmethod
    def _quiet_outcome(call, db: Session) -> str:
        """Hung up or gone quiet: did they ever say anything?"""
        spoke = any(t.role == "customer" for t in core.get_turns(call.id, db))
        return "unresolved" if spoke else "no_answer"

    async def _record_end(self) -> None:
        """If the caller hung up, the books are still open: close them."""
        db = next(get_db())
        try:
            call = core.get_call(self.call_id, db)
            if call is not None and call.status == "in_progress":
                await core.end_call(call, self._quiet_outcome(call, db), db)
        finally:
            db.close()
