# Kural Sevai v3 — Tamil voice complaints, fully local

**Speak it, File it.** No login, no OTP, no typing — and now **no API key,
no cloud, no internet after setup.** The voice models run inside the
project itself, on your own laptop.

## What runs where

| Piece | Model | Size | Runs on |
|---|---|---|---|
| Speech-to-text | faster-whisper **base** (int8, CPU) | ~140 MB | Your laptop |
| Text-to-speech | Piper **ta_IN-rasa_female-medium** (ONNX) | ~64 MB | Your laptop |
| Complaint logic | Pure Python (SQLite) | — | Your laptop |

Total one-time download: **~205 MB**. Runtime RAM: a few hundred MB.
No GPU, no torch, no key, no account. After setup, unplug the internet
and the mic loop still works — that is the honest demo story: the app
works even when the judge has no key and no network.

## Setup (once, ~5 minutes)

```bash
pip install -r requirements.txt
python setup_models.py      # downloads both models into models/
python app/server.py         # http://localhost:8000
```

Or with Docker (models download during the build, once):

```bash
docker compose up --build
```

If the page shows "Voice models missing", run `setup_models.py` again —
the server still starts, it just cannot hear or speak until the models
are on disk.

On Windows, the install command is exactly `pip install -r requirements.txt`
(with `-r`). `pip install requirements.txt` without `-r` tries to install
a package literally called "requirements.txt" and fails. Nothing here
needs Microsoft C++ Build Tools — if pip asks for it, the `av` line in
requirements.txt is wrong; it must be unpinned.

## How it works

1. Tap the mic, speak Tamil. The browser records **16kHz mono WAV**
   straight from the mic (Web Audio API — no MediaRecorder, no ffmpeg).
2. Whisper transcribes it (forced `language="ta"`), the complaint logic
   understands it, and Piper speaks the Tamil reply back.
3. Say **"ஆமாம்"** to confirm — a ticket is filed (KS-2026-1042, …).
   Status and Reopen work by voice or by the buttons.

## Demo tip — speak pure Tamil

Verified 29 Nov 2026: Whisper base transcribes clear, formal Tamil
near-perfectly in ~3s ("என் தெருவில் தெரு விளக்கு வேலை செய்யவில்லை").
English loanwords inside Tamil speech ("street light") are garbled by
every local model size — so in the demo say **"தெரு விளக்கு"**, not
"street light". The complaint logic matches Tamil keywords, so the
ticket still files correctly. Say **"ஆமாம்"** clearly, a full beat, to
confirm — a mumbled one-word answer is the local model's weakest case.

## Honest limits

- **Local models are weaker than cloud ones.** Clear, slow Tamil works
  well; fast mumbling, heavy background noise, or code-mixed Tanglish
  can be misheard. The app asks for confirmation before filing, so a
  misheard complaint never becomes a wrong ticket.
- **This is a web voice loop, not a real phone call.** The deck says so
  plainly. The "phone call" version needs a telephony provider.
- **Vosk was checked and rejected**: it has no Tamil model at all
  (official model list, 29 Nov 2026). Whisper base is the smallest
  local model that handles Tamil reliably here.
- Docker build is **not verified** in this environment (no Docker here)
  — the plain-Python path above is the verified one.

## Tests

```bash
python -m pytest tests/ -q
```

## Files

- `app/server.py` — stdlib web server (port 8000)
- `app/voice.py` — local STT + TTS engine
- `app/logic.py` — complaint understanding, SQLite, officials list
- `static/index.html` — the civic green/amber page + WAV mic recorder
- `setup_models.py` — one-time model download
- `models/` — downloaded models (gitignored, never commit)
