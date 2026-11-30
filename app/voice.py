"""Kural Sevai v3 voice engine — fully local, no API keys, no internet.

STT: faster-whisper "base" model (int8, CPU, ~140 MB). Whisper runs on
this machine and understands Tamil when forced to language="ta".
TTS: Piper "ta_IN-rasa_female-medium" (ONNX, ~64 MB). Neural Tamil voice,
CPU, no cloud.

Models live in models/ (downloaded once by setup_models.py). After that
the whole voice loop works offline.

Verified 29 Nov 2026 on real Tamil audio (synthetic Tamil voice):
  base + language="ta" + beam_size=5 transcribed clear formal Tamil
  ("En theruvil theru vilakku velai seiyyavillai") near-perfectly in ~3s.
  tiny was faster but garbled more; small was slower (8s/clip) and no
  better on the loanwords. "Street light" spoken as English inside Tamil
  speech is garbled by every size — the demo speaks pure Tamil
  ("theru vilakku") instead. Vosk was checked first: it has NO Tamil
  model at all (official list, 29 Nov 2026), so it is not an option.

  PyAV note: faster-whisper imports `av` at startup, and its audio
  decoder calls av.open(..., metadata_errors="ignore") — a kwarg newer
  av versions removed, so passing a file path crashes with av>=14.
  We never call that decoder: the WAV is decoded here with the stdlib
  `wave` module and passed to Whisper as a numpy array, so any av that
  installs works. Do NOT pin av==13.0.0: it has no wheel for Python
  3.14, so pip tries to build it from C source and fails without
  Microsoft Visual C++ Build Tools (broke Juno's install, 29 Nov 2026).
  requirements.txt leaves av unpinned on purpose.
"""
import io
import os
import wave

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(ROOT, "models")
WHISPER_DIR = os.path.join(MODELS_DIR, "fw")
PIPER_ONNX = os.path.join(MODELS_DIR, "ta_IN-rasa_female-medium.onnx")

STT_MODEL = "faster-whisper base (int8, CPU)"
TTS_MODEL = "piper ta_IN-rasa_female-medium"
WHISPER_SIZE = "base"

_stt = None
_tts = None
_stt_error = None
_tts_error = None


class VoiceError(Exception):
    def __init__(self, message):
        super().__init__(message)
        self.message = message


def _find_whisper_model():
    """Return the cached Whisper model.bin, or None when not downloaded."""
    if not os.path.isdir(WHISPER_DIR):
        return None
    for dirpath, _dirs, files in os.walk(WHISPER_DIR):
        if "model.bin" in files:
            return os.path.join(dirpath, "model.bin")
    return None


def configured():
    """True when both model files are on disk."""
    return _find_whisper_model() is not None and os.path.exists(PIPER_ONNX)


def missing():
    """Human-readable list of what still needs downloading."""
    out = []
    if _find_whisper_model() is None:
        out.append("Whisper base model (STT)")
    if not os.path.exists(PIPER_ONNX):
        out.append("Piper Tamil voice (TTS)")
    return out


def _load_stt():
    global _stt, _stt_error
    if _stt is not None:
        return _stt
    if _stt_error is not None:
        raise VoiceError(_stt_error)
    if _find_whisper_model() is None:
        # Never let WhisperModel() silently start a big download here —
        # setup_models.py owns downloads; the server must fail fast with
        # a clear message instead.
        _stt_error = ("Whisper base model not downloaded yet — "
                      "run: python setup_models.py")
        raise VoiceError(_stt_error)
    try:
        from faster_whisper import WhisperModel
        _stt = WhisperModel(WHISPER_SIZE, device="cpu", compute_type="int8",
                            download_root=WHISPER_DIR)
        return _stt
    except Exception as err:
        _stt_error = f"Whisper model failed to load: {err}"
        raise VoiceError(_stt_error)


def _load_tts():
    global _tts, _tts_error
    if _tts is not None:
        return _tts
    if _tts_error is not None:
        raise VoiceError(_tts_error)
    if not os.path.exists(PIPER_ONNX):
        _tts_error = ("Piper Tamil voice not downloaded yet — "
                      "run: python setup_models.py")
        raise VoiceError(_tts_error)
    try:
        from piper import PiperVoice
        _tts = PiperVoice.load(PIPER_ONNX)
        return _tts
    except Exception as err:
        _tts_error = f"Piper voice failed to load: {err}"
        raise VoiceError(_tts_error)


def _wav_to_float32(audio_bytes):
    """Decode WAV bytes to a float32 numpy array at 16kHz mono.

    Standard library + numpy only — no PyAV, no ffmpeg, no compiler.
    The browser always sends 16kHz mono 16-bit PCM; other rates,
    channels and widths are converted defensively.
    """
    import numpy as np

    with wave.open(io.BytesIO(audio_bytes), "rb") as w:
        n_channels = w.getnchannels()
        sampwidth = w.getsampwidth()
        rate = w.getframerate()
        frames = w.readframes(w.getnframes())
    if sampwidth == 2:
        pcm = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sampwidth == 1:
        pcm = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32)
               - 128.0) / 128.0
    elif sampwidth == 4:
        pcm = np.frombuffer(frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise VoiceError(f"unsupported audio sample width: {sampwidth * 8}-bit")
    if n_channels > 1:
        pcm = pcm.reshape(-1, n_channels).mean(axis=1)
    if rate != 16000:
        # linear-interpolation resample to 16kHz
        n_out = int(round(len(pcm) * 16000 / rate))
        idx = np.linspace(0, len(pcm) - 1, n_out)
        pcm = np.interp(idx, np.arange(len(pcm)), pcm).astype(np.float32)
    return pcm


def transcribe(audio_bytes):
    """Transcribe WAV bytes to Tamil text. Raises VoiceError."""
    model = _load_stt()
    try:
        pcm = _wav_to_float32(audio_bytes)
    except VoiceError:
        raise
    except Exception as err:
        raise VoiceError(f"could not read the audio: {err}")
    if len(pcm) < 1600:  # under 0.1s — almost certainly empty
        return ""
    try:
        # Pass a numpy array, NOT a file path: faster-whisper's file
        # decoder calls av.open with a kwarg newer av removed, so a
        # path crashes. The array path skips its decoder entirely.
        segments, _info = model.transcribe(pcm, language="ta", beam_size=5)
        return "".join(seg.text for seg in segments).strip()
    except VoiceError:
        raise
    except Exception as err:
        raise VoiceError(f"could not understand the audio: {err}")


def speak(text):
    """Synthesise Tamil text to WAV bytes. Returns (bytes, "audio/wav")."""
    voice = _load_tts()
    buf = io.BytesIO()
    try:
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(voice.config.sample_rate)
            voice.synthesize_wav(text, w)
    except Exception as err:
        raise VoiceError(f"could not make the voice reply: {err}")
    return buf.getvalue(), "audio/wav"


def warm_up():
    """Load both models now (server start) so the first mic tap is fast.
    Returns {"stt": bool, "tts": bool, "errors": [...]}. Never raises."""
    status = {"stt": False, "tts": False, "errors": []}
    try:
        _load_stt()
        status["stt"] = True
    except VoiceError as err:
        status["errors"].append(err.message)
    try:
        _load_tts()
        status["tts"] = True
    except VoiceError as err:
        status["errors"].append(err.message)
    return status
