"""Phone-line audio: 8 kHz PCM helpers, G.711, and end-of-speech detection.

Every phone line in :mod:`phone_lines` speaks the same format to the call
engine: 16-bit little-endian mono PCM at 8 kHz, in 20 ms frames. 3CX uses
that format on the wire; SIP lines wrap it in G.711. Nothing here touches
the network or a model, so all of it is unit-testable.
"""

from __future__ import annotations

import io
import wave
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SAMPLE_RATE = 8000
FRAME_MS = 20
_SILENT = 0.003  # -50 dBFS
_KEEP_BEFORE, _KEEP_AFTER = 3, 10  # frames kept so words aren't clipped and sentences don't run together
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * 2
SILENCE = b"\x00" * FRAME_BYTES

# Speech is brought to a steady level so quiet voice profiles are still
# audible on a handset, without clipping loud ones.
_TARGET_RMS = 0.12
_PEAK_LIMIT = 0.89
_MAX_GAIN = 6.0


def ms_to_bytes(ms: float) -> int:
    return int(SAMPLE_RATE * ms / 1000) * 2


def bytes_to_ms(n: int) -> float:
    return n / 2 / SAMPLE_RATE * 1000


# ── G.711 ──────────────────────────────────────────────────────────────


def _build_ulaw_decode() -> np.ndarray:
    code = ~np.arange(256, dtype=np.int32) & 0xFF
    magnitude = (((code & 0x0F) << 3) + 0x84) << ((code & 0x70) >> 4)
    return np.where(code & 0x80, 0x84 - magnitude, magnitude - 0x84).astype(np.int16)


def _build_alaw_decode() -> np.ndarray:
    code = np.arange(256, dtype=np.int32) ^ 0x55
    segment = (code & 0x70) >> 4
    base = (code & 0x0F) << 4
    magnitude = np.where(segment == 0, base + 8, (base + 0x108) << np.maximum(segment - 1, 0))
    return np.where(code & 0x80, magnitude, -magnitude).astype(np.int16)


def _build_encode(decode: np.ndarray) -> np.ndarray:
    """Nearest-value lookup for all 65536 samples, derived from the decode
    table so the two can never disagree."""
    order = np.argsort(decode, kind="stable")
    levels = decode[order].astype(np.int32)
    samples = np.arange(-32768, 32768, dtype=np.int32)
    right = np.clip(np.searchsorted(levels, samples), 1, len(levels) - 1)
    left = right - 1
    nearest = np.where(samples - levels[left] <= levels[right] - samples, left, right)
    return order[nearest].astype(np.uint8)


_ULAW_DECODE = _build_ulaw_decode()
_ALAW_DECODE = _build_alaw_decode()
_ULAW_ENCODE = _build_encode(_ULAW_DECODE)
_ALAW_ENCODE = _build_encode(_ALAW_DECODE)
# Two codes mean "silence"; phone systems use and look for these.
_ULAW_ENCODE[32768], _ALAW_ENCODE[32768] = 0xFF, 0xD5


def _encode(pcm: bytes, table: np.ndarray) -> bytes:
    return table[np.frombuffer(pcm, dtype="<i2").astype(np.int32) + 32768].tobytes()


def _decode(data: bytes, table: np.ndarray) -> bytes:
    return table[np.frombuffer(data, dtype=np.uint8)].astype("<i2").tobytes()


def pcm_to_ulaw(pcm: bytes) -> bytes:
    return _encode(pcm, _ULAW_ENCODE)


def ulaw_to_pcm(data: bytes) -> bytes:
    return _decode(data, _ULAW_DECODE)


def pcm_to_alaw(pcm: bytes) -> bytes:
    return _encode(pcm, _ALAW_ENCODE)


def alaw_to_pcm(data: bytes) -> bytes:
    return _decode(data, _ALAW_DECODE)


# ── Conversion ─────────────────────────────────────────────────────────


def resample(audio: np.ndarray, rate_in: int, rate_out: int = SAMPLE_RATE) -> np.ndarray:
    """Band-limited resample of mono float audio. Speech for a phone line
    needs a clean cut below 4 kHz more than it needs a perfect passband."""
    if rate_in == rate_out or audio.size == 0:
        return audio.astype(np.float32)
    if rate_out < rate_in:
        cutoff = 0.45 * rate_out / rate_in  # cycles per input sample
        half = int(np.ceil(16 / cutoff / 2))
        n = np.arange(-half, half + 1)
        kernel = 2 * cutoff * np.sinc(2 * cutoff * n) * np.hamming(n.size)
        audio = np.convolve(audio, kernel / kernel.sum(), mode="same")
    count = round(audio.size * rate_out / rate_in)
    positions = np.arange(count) * (rate_in / rate_out)
    return np.interp(positions, np.arange(audio.size), audio).astype(np.float32)


def _read_wav(path: Path) -> tuple[np.ndarray, int]:
    try:
        import soundfile as sf  # reads float and 24-bit WAV, FLAC, OGG …
    except ImportError:
        with wave.open(str(path), "rb") as w:
            if w.getsampwidth() != 2:
                raise ValueError("Only 16-bit WAV can be read without the soundfile package.") from None
            raw = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
            return raw.reshape(-1, w.getnchannels()).mean(axis=1), w.getframerate()
    data, rate = sf.read(str(path), dtype="float32", always_2d=True)
    return data.mean(axis=1), int(rate)


def _level(audio: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak < 1e-4:
        return audio
    voiced = audio[np.abs(audio) > peak * 0.05]
    rms = float(np.sqrt(np.mean(voiced**2)))
    gain = min(_TARGET_RMS / max(rms, 1e-6), _MAX_GAIN, _PEAK_LIMIT / peak)
    return audio * gain


def _trim(audio: np.ndarray) -> np.ndarray:
    """Cut the silence speech engines leave around a clip. Up to half a
    second at each end: the caller waits through it, and until it has played
    the agent seems to be still talking."""
    size = FRAME_BYTES // 2
    frames = audio[: len(audio) // size * size].reshape(-1, size)
    if not len(frames):
        return audio
    loud = np.flatnonzero(np.sqrt((frames**2).mean(axis=1)) > _SILENT)
    if not len(loud):
        return audio
    first, last = max(0, loud[0] - _KEEP_BEFORE), loud[-1] + 1 + _KEEP_AFTER
    return audio[first * size : last * size]


def load_for_phone(path: str | Path) -> bytes:
    """Read a generated speech file as phone-ready PCM."""
    audio, rate = _read_wav(Path(path))
    audio = _level(_trim(resample(audio, rate)))
    return (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()


def pcm_to_wav(pcm: bytes, rate: int = SAMPLE_RATE) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return out.getvalue()


def level_db(pcm: bytes) -> float:
    """Loudness of a chunk in dBFS (0 is full scale, -90 is silence)."""
    if len(pcm) < 2:
        return -90.0
    samples = np.frombuffer(pcm[: len(pcm) // 2 * 2], dtype="<i2").astype(np.float32)
    samples -= samples.mean()  # some gateways add a DC offset
    rms = float(np.sqrt(np.mean(samples**2))) / 32768
    return max(-90.0, 20 * float(np.log10(max(rms, 1e-9))))


class Reframer:
    """Turns arbitrary byte chunks (HTTP reads, RTP payloads) into 20 ms frames."""

    def __init__(self) -> None:
        self._rest = b""

    def feed(self, chunk: bytes) -> list[bytes]:
        data = self._rest + chunk
        cut = len(data) // FRAME_BYTES * FRAME_BYTES
        self._rest = data[cut:]
        return [data[i : i + FRAME_BYTES] for i in range(0, cut, FRAME_BYTES)]


# How far back to look for the quietest moment on the line.
_NOISE_WINDOW_MS = 1500


# ── End-of-speech detection ────────────────────────────────────────────


@dataclass
class SpeechStart:
    """Someone started talking."""


@dataclass
class SpeechEnd:
    """They stopped. ``audio`` is the whole utterance with a short lead-in."""

    audio: bytes
    speech_ms: int


class TurnDetector:
    """Decides when the caller starts and stops talking.

    Works on loudness relative to a noise floor it learns from the line, so
    it adapts to a quiet office and a noisy street without tuning. While
    the agent is speaking (``agent_speaking=True``) it asks for louder and
    longer speech, so the agent's own echo and a cough don't cut it off.
    """

    def __init__(
        self,
        *,
        end_silence_ms: int = 700,
        start_ms: int = 100,
        barge_in_ms: int = 300,
        max_utterance_ms: int = 30_000,
        pre_roll_ms: int = 300,
    ) -> None:
        self.end_frames = max(1, end_silence_ms // FRAME_MS)
        self.start_frames = max(1, start_ms // FRAME_MS)
        self.barge_in_frames = max(1, barge_in_ms // FRAME_MS)
        self.max_frames = max_utterance_ms // FRAME_MS
        self._pre_roll: deque[bytes] = deque(maxlen=(pre_roll_ms + max(start_ms, barge_in_ms)) // FRAME_MS)
        self._recent: deque[bool] = deque(maxlen=max(self.start_frames, self.barge_in_frames) + 2)
        self._floor = -60.0
        self._levels: deque[float] = deque(maxlen=_NOISE_WINDOW_MS // FRAME_MS)
        self._utterance: list[bytes] = []
        self._voiced = 0
        self._quiet_run = 0
        self.speaking = False

    @property
    def noise_floor_db(self) -> float:
        return self._floor

    def _threshold(self, agent_speaking: bool) -> float:
        margin = 16.0 if agent_speaking else 10.0
        return min(max(self._floor + margin, -42.0 if agent_speaking else -48.0), -18.0)

    def _learn(self, db: float) -> None:
        # Drop to a quieter floor quickly, rise slowly: a long word must not
        # be mistaken for the line getting noisier.
        rate = 0.2 if db < self._floor else 0.01
        self._floor += (db - self._floor) * rate
        self._floor = min(max(self._floor, -75.0), -30.0)

    def _learn_steady_noise(self, db: float) -> None:
        """Speech always has gaps. If even the quietest moment of the last
        second and a half is loud, that is the line: a fan, traffic, hiss.
        Without this, steady noise would look like someone who never stops
        talking."""
        self._levels.append(db)
        if len(self._levels) == self._levels.maxlen and (low := min(self._levels)) > self._floor:
            self._floor = min(self._floor + (low - self._floor) * 0.1, -30.0)

    def feed(self, frame: bytes, *, agent_speaking: bool = False) -> SpeechStart | SpeechEnd | None:
        db = level_db(frame)
        self._learn_steady_noise(db)
        threshold = self._threshold(agent_speaking and not self.speaking)
        # Hysteresis: once someone is talking, quieter syllables still count.
        active = db > (threshold - 4.0 if self.speaking else threshold)
        if not self.speaking:
            if not active:
                self._learn(db)
            self._pre_roll.append(frame)
            self._recent.append(active)
            need = self.barge_in_frames if agent_speaking else self.start_frames
            if active and sum(self._recent) >= need:
                self.speaking = True
                self._utterance = list(self._pre_roll)
                self._voiced = sum(self._recent)
                self._quiet_run = 0
                self._pre_roll.clear()
                self._recent.clear()
                return SpeechStart()
            return None

        self._utterance.append(frame)
        if active:
            self._voiced += 1
            self._quiet_run = 0
        else:
            self._quiet_run += 1
            self._learn(db)
        if self._quiet_run >= self.end_frames or len(self._utterance) >= self.max_frames:
            return self._finish()
        return None

    def _finish(self) -> SpeechEnd:
        # Keep a little trailing silence: speech recognition clips the last
        # consonant without it.
        trim = max(0, self._quiet_run - 10)
        frames = self._utterance[: len(self._utterance) - trim] if trim else self._utterance
        end = SpeechEnd(audio=b"".join(frames), speech_ms=self._voiced * FRAME_MS)
        self.reset()
        return end

    def reset(self) -> None:
        self.speaking = False
        self._utterance = []
        self._voiced = 0
        self._quiet_run = 0
        self._recent.clear()
        self._pre_roll.clear()
