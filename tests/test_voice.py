"""Local voice engine tests — no models on disk, no network.

The real models (~205 MB) are downloaded by setup_models.py and are
absent in a fresh checkout, so these tests check the missing-models
behaviour and the STT/TTS plumbing with fakes. Live model behaviour was
verified separately on real Tamil audio (29 Nov 2026): faster-whisper
base + Piper ta_IN-rasa_female-medium.
"""
import io
import os
import sys
import wave

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

import pytest

import voice


@pytest.fixture(autouse=True)
def no_models(tmp_path, monkeypatch):
    """Point the engine at an empty models dir, so these tests pass
    whether or not the real ~205 MB models were downloaded here."""
    monkeypatch.setattr(voice, "WHISPER_DIR", str(tmp_path / "fw"))
    monkeypatch.setattr(voice, "PIPER_ONNX", str(tmp_path / "voice.onnx"))


def test_missing_models_reported_clearly():
    assert voice.configured() is False
    missing = voice.missing()
    assert len(missing) == 2
    assert any("Whisper" in m for m in missing)
    assert any("Piper" in m for m in missing)
    with pytest.raises(voice.VoiceError) as exc:
        voice.transcribe(b"fake-wav")
    assert "setup_models.py" in exc.value.message
    with pytest.raises(voice.VoiceError) as exc2:
        voice.speak("வணக்கம்")
    assert "setup_models.py" in exc2.value.message


def test_warm_up_never_raises_and_reports_missing():
    status = voice.warm_up()
    assert status["stt"] is False
    assert status["tts"] is False
    assert status["errors"]
    assert all("setup_models.py" in e for e in status["errors"])


class _Seg:
    def __init__(self, text):
        self.text = text


class _FakeWhisper:
    def transcribe(self, audio, language=None, beam_size=None):
        assert language == "ta"
        # voice.py passes a numpy array, never a file path — that is
        # what keeps the broken PyAV decoder out of the loop.
        import numpy as np
        assert isinstance(audio, np.ndarray)
        assert audio.dtype == np.float32
        return [_Seg("என் தெருவில் "), _Seg("தெரு விளக்கு வேலை செய்யவில்லை")], None


def test_transcribe_joins_segments(monkeypatch):
    monkeypatch.setattr(voice, "_load_stt", lambda: _FakeWhisper())
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 16000)  # 1s of silence, valid WAV
    text = voice.transcribe(buf.getvalue())
    assert text == "என் தெருவில் தெரு விளக்கு வேலை செய்யவில்லை"


def test_wav_decoding_to_float32():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x40\x00\xc0")  # +0.5, -0.5
    arr = voice._wav_to_float32(buf.getvalue())
    import numpy as np
    assert arr.dtype == np.float32
    assert len(arr) == 2
    assert abs(arr[0] - 0.5) < 0.01
    assert abs(arr[1] - (-0.5)) < 0.01


class _FakeCfg:
    sample_rate = 22050


class _FakePiper:
    config = _FakeCfg()

    def synthesize_wav(self, text, wav_file):
        assert text
        wav_file.writeframes(b"\x00\x00" * 2205)  # 0.1s of silence


def test_speak_returns_valid_wav(monkeypatch):
    monkeypatch.setattr(voice, "_load_tts", lambda: _FakePiper())
    data, mime = voice.speak("உங்கள் புகார் பதிவாகிவிட்டது.")
    assert mime == "audio/wav"
    assert data[:4] == b"RIFF"
    with wave.open(io.BytesIO(data), "rb") as w:
        assert w.getnchannels() == 1
        assert w.getsampwidth() == 2
        assert w.getframerate() == 22050
        assert w.getnframes() == 2205
