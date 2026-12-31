"""One live phone call's audio, whichever phone system carries it.

:class:`CallLeg` owns the parts 3CX and SIP have in common: a queue of
incoming 20 ms frames, a real-time-paced outgoing stream that can be
paused, resumed or cleared mid-sentence, and an orderly end. The two line
drivers (:mod:`threecx`, :mod:`sip`) subclass it and only add how a frame
is sent, how to hang up and how to transfer.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from collections import deque

from .call_audio import FRAME_BYTES, FRAME_MS, SILENCE, Reframer

logger = logging.getLogger(__name__)

_FRAME_S = FRAME_MS / 1000
# After the agent stops, its own voice can still echo back for a moment.
_ECHO_TAIL_S = 0.25
_MAX_INPUT_BACKLOG = 500  # frames; 10 s


class DialError(RuntimeError):
    """An outbound call didn't connect. ``outcome`` is what to record:
    ``no_answer`` (try again later) or ``error`` (something is wrong)."""

    def __init__(self, message: str, *, outcome: str = "no_answer") -> None:
        super().__init__(message)
        self.outcome = outcome


class CallLeg:
    def __init__(self, *, number: str | None, name: str | None = None) -> None:
        self.number = number
        self.name = name
        self.closed = asyncio.Event()
        self.close_reason: str | None = None
        self._in: asyncio.Queue[bytes] = asyncio.Queue()
        self._reframe = Reframer()
        self._last_read = 0.0
        self._gap: int = 0
        self._out: deque[bytes] = deque()
        self._drained = asyncio.Event()
        self._drained.set()
        self._paused = False
        self._last_voice = float("-inf")
        self._pump_task: asyncio.Task | None = None

    # ── For the line driver ────────────────────────────────────────────

    async def _send_frame(self, frame: bytes) -> None:
        raise NotImplementedError

    async def _hang_up(self) -> None:
        raise NotImplementedError

    async def _transfer(self, destination: str) -> None:
        raise NotImplementedError

    def start_audio(self) -> None:
        self._last_read = asyncio.get_running_loop().time()
        self._pump_task = asyncio.create_task(self._pump(), name="call-leg-audio")

    def feed(self, pcm: bytes) -> None:
        """Audio from the caller, in chunks of any size."""
        for frame in self._reframe.feed(pcm):
            if self._in.qsize() >= _MAX_INPUT_BACKLOG:
                self._in.get_nowait()
            self._in.put_nowait(frame)

    def mark_closed(self, reason: str) -> None:
        """The call is over at the phone system's end."""
        if not self.closed.is_set():
            self.close_reason = reason
            self.closed.set()
            self._drained.set()

    # ── For the conversation ───────────────────────────────────────────

    async def read(self) -> bytes | None:
        """The next 20 ms of the caller, or None once the call has ended.
        Lines that send nothing during silence get the silence filled in, so
        the end of a sentence is always noticed."""
        loop = asyncio.get_running_loop()
        if self._gap > 0:
            self._gap -= 1
            return SILENCE
        while not self.closed.is_set():
            try:
                frame = await asyncio.wait_for(self._in.get(), 0.1)
            except TimeoutError:
                missed = int((loop.time() - self._last_read) / _FRAME_S)
                self._last_read = loop.time()
                self._gap = max(0, missed - 1)
                return SILENCE
            self._last_read = loop.time()
            return frame
        return None

    def play(self, pcm: bytes) -> None:
        if self.closed.is_set() or not pcm:
            return
        self._drained.clear()
        for i in range(0, len(pcm), FRAME_BYTES):
            self._out.append(pcm[i : i + FRAME_BYTES].ljust(FRAME_BYTES, b"\x00"))

    def pause(self) -> None:
        self._paused = True

    def resume(self) -> None:
        self._paused = False

    def clear(self) -> None:
        self._out.clear()
        self._paused = False
        self._drained.set()

    @property
    def paused(self) -> bool:
        return self._paused

    @property
    def queued_ms(self) -> int:
        return len(self._out) * FRAME_MS

    @property
    def speaking(self) -> bool:
        """The caller is hearing the agent right now (or its echo)."""
        if self._out and not self._paused:
            return True
        return asyncio.get_running_loop().time() - self._last_voice < _ECHO_TAIL_S

    async def drained(self) -> None:
        """Everything queued has been played (or the call ended)."""
        await self._drained.wait()

    async def hangup(self) -> None:
        if not self.closed.is_set():
            try:
                await self._hang_up()
            except Exception:
                logger.warning("Hanging up failed", exc_info=True)
            self.mark_closed("agent hung up")
        await self._stop_audio()

    async def transfer(self, destination: str) -> None:
        """Hand the caller to ``destination`` and leave the call. Raises if
        the phone system refuses; the caller is then still on this leg."""
        await self._transfer(destination)
        self.mark_closed("transferred")
        await self._stop_audio()

    async def _stop_audio(self) -> None:
        task, self._pump_task = self._pump_task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await task

    async def _pump(self) -> None:
        """Send one frame every 20 ms for as long as the call lasts: speech
        when there is some, silence otherwise."""
        loop = asyncio.get_running_loop()
        due = loop.time()
        while not self.closed.is_set():
            frame = SILENCE
            if self._out and not self._paused:
                frame = self._out.popleft()
                self._last_voice = loop.time()
                if not self._out:
                    self._drained.set()
            try:
                await self._send_frame(frame)
            except Exception:
                logger.debug("Sending call audio failed", exc_info=True)
            due += _FRAME_S
            wait = due - loop.time()
            if wait > 0:
                await asyncio.sleep(wait)
            elif wait < -0.2:
                due = loop.time()  # the process stalled: carry on, don't rush to catch up


class IncomingCall:
    """A call ringing on a line, not yet answered."""

    def __init__(self, *, number: str | None, name: str | None = None, called: str | None = None) -> None:
        self.number = number
        self.name = name
        self.called = called
        self.gone = asyncio.Event()  # the caller gave up

    async def answer(self) -> CallLeg:
        raise NotImplementedError

    async def reject(self, destination: str | None = None) -> None:
        """Turn the call away, or send it to ``destination`` if given."""
        raise NotImplementedError
