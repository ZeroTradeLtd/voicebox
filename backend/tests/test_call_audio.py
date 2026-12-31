"""Phone audio: codecs, resampling, framing and deciding when someone speaks."""

from __future__ import annotations

import wave

import numpy as np
import pytest

from backend.services import call_audio as ca
from backend.services.call_audio import FRAME_BYTES, SpeechEnd, SpeechStart, TurnDetector
from backend.tests.fake_3cx import pitch, tone

SILENCE = b"\x00" * FRAME_BYTES


def noise(level: float, seconds: float, seed: int = 1) -> bytes:
    samples = np.random.default_rng(seed).normal(0, level, int(8000 * seconds))
    return np.clip(samples, -32768, 32767).astype("<i2").tobytes()


def frames(pcm: bytes) -> list[bytes]:
    return [pcm[i : i + FRAME_BYTES] for i in range(0, len(pcm), FRAME_BYTES)]


def run(detector: TurnDetector, pcm: bytes, **kw) -> list[tuple[int, object]]:
    """Events with the time in ms at which each was raised."""
    events = ((n * 20, detector.feed(f, **kw)) for n, f in enumerate(frames(pcm)))
    return [(ms, e) for ms, e in events if e is not None]


@pytest.mark.parametrize(
    ("encode", "decode", "silence"),
    [(ca.pcm_to_ulaw, ca.ulaw_to_pcm, b"\xff"), (ca.pcm_to_alaw, ca.alaw_to_pcm, b"\xd5")],
)
def test_phone_codecs(encode, decode, silence):
    assert encode(b"\x00\x00") == silence
    pcm = tone(440, 0.5)
    back = np.frombuffer(decode(encode(pcm)), dtype="<i2").astype(float)
    original = np.frombuffer(pcm, dtype="<i2").astype(float)
    assert 10 * np.log10((original**2).mean() / ((back - original) ** 2).mean()) > 35
    # Every code survives a round trip.
    codes = bytes(range(256))
    assert decode(encode(decode(codes))) == decode(codes)


@pytest.mark.parametrize("rate", [16000, 22050, 24000, 44100, 48000])
def test_generated_speech_becomes_phone_audio(tmp_path, rate):
    """The voice stays, and what a phone line can't carry doesn't fold back."""
    t = np.arange(rate) / rate
    mix = 0.3 * np.sin(2 * np.pi * 1000 * t) + 0.3 * np.sin(2 * np.pi * 7000 * t)
    with wave.open(str(tmp_path / "x.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes((mix * 32767).astype("<i2").tobytes())
    pcm = ca.load_for_phone(tmp_path / "x.wav")
    assert abs(len(pcm) / 16000 - 1) < 0.01
    assert abs(pitch(pcm) - 1000) < 5
    spectrum = np.abs(np.fft.rfft(np.frombuffer(pcm, dtype="<i2") * np.hanning(len(pcm) // 2)))
    hz = np.fft.rfftfreq(len(pcm) // 2, 1 / 8000)
    alias = spectrum[(hz > 1100)].max() / spectrum.max()
    assert alias < 0.01


def test_silence_around_a_clip_is_trimmed(tmp_path):
    quiet = b"\x00" * 16000 * 2
    with wave.open(str(tmp_path / "x.wav"), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(quiet + (np.sin(np.arange(16000) / 5) * 9000).astype("<i2").tobytes() + quiet)
    pcm = ca.load_for_phone(tmp_path / "x.wav")
    assert 1.1 < len(pcm) / 16000 < 1.35, "a second of speech, with a breath either side"
    assert ca.level_db(pcm[:640]) < -50 < ca.level_db(pcm[2000:3000])


def test_frames_are_cut_from_any_chunks():
    reframe, pcm = ca.Reframer(), tone(440, 0.1)
    out = [f for i in range(0, len(pcm), 77) for f in reframe.feed(pcm[i : i + 77])]
    assert b"".join(out) == pcm
    assert {len(f) for f in out} == {FRAME_BYTES}


def test_one_utterance():
    speech = SILENCE * 25 + tone(300, 0.6) + SILENCE * 50
    (began, start), (ended, end) = run(TurnDetector(), speech)
    assert isinstance(start, SpeechStart)
    assert isinstance(end, SpeechEnd)
    assert 500 <= began <= 640
    assert 1700 <= ended <= 1860, "about 0.7 s after the last word"
    assert 550 <= end.speech_ms <= 650
    assert tone(300, 0.6)[:3200] in end.audio, "the first word is not clipped"


def test_a_pause_between_words_is_not_the_end():
    speech = SILENCE * 10 + tone(300, 0.4) + SILENCE * 20 + tone(300, 0.4) + SILENCE * 50
    assert len(run(TurnDetector(), speech)) == 2


def test_clicks_are_ignored():
    speech = (SILENCE * 20 + tone(300, 0.04)) * 5
    assert run(TurnDetector(), speech) == []


@pytest.mark.parametrize("level", [60, 250, 700])
def test_speech_is_found_in_steady_noise(level):
    """A fan or traffic must neither count as talking for ever nor hide the
    caller."""
    detector = TurnDetector()
    run(detector, noise(level, 6))
    speech = np.frombuffer(tone(300, 0.6), dtype="<i2")
    background = np.frombuffer(noise(level, 2.4, seed=2), dtype="<i2").astype(int)
    background[4000 : 4000 + len(speech)] += speech
    detector.reset()
    events = run(detector, np.clip(background, -32768, 32767).astype("<i2").tobytes())
    assert [type(e) for _, e in events] == [SpeechStart, SpeechEnd]


def test_the_agents_own_echo_is_not_an_interruption():
    echo = (np.frombuffer(tone(600, 2), dtype="<i2") * 0.03).astype("<i2").tobytes()
    assert run(TurnDetector(), echo, agent_speaking=True) == []
    assert run(TurnDetector(), tone(300, 0.5), agent_speaking=True), "but someone talking over it is"
