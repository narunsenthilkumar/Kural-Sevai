"""One-time setup for Kural Sevai v3 — downloads the local voice models.

Run once (needs internet this one time):
    python setup_models.py

Downloads (~205 MB total, stored in models/):
  1. faster-whisper "base" model, ~140 MB (Tamil speech-to-text)
  2. Piper Tamil voice ta_IN-rasa_female-medium, ~64 MB (text-to-speech)

After this, the app runs fully offline — no API key, no internet needed,
nothing leaves the machine. Models are gitignored; never commit them.
"""
import os
import sys
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(ROOT, "models")
FW_DIR = os.path.join(MODELS_DIR, "fw")
PIPER_BASE = ("https://huggingface.co/tinisoft/"
              "piper-ta_IN-rasa_female-medium/resolve/main/")
PIPER_FILES = ["ta_IN-rasa_female-medium.onnx",
               "ta_IN-rasa_female-medium.onnx.json"]


def download(url, dest):
    print(f"  {os.path.basename(dest)} ...", flush=True)
    urllib.request.urlretrieve(url, dest)
    print(f"  done: {os.path.getsize(dest) / 1e6:.1f} MB", flush=True)


def main():
    os.makedirs(FW_DIR, exist_ok=True)

    print("1/2 Whisper base model (STT, ~140 MB)")
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        print("faster-whisper is not installed. Run first:")
        print("  pip install -r requirements.txt")
        return 1
    WhisperModel("base", device="cpu", compute_type="int8",
                 download_root=FW_DIR)
    print("  Whisper base ready.")

    print("2/2 Piper Tamil voice (TTS, ~64 MB)")
    for name in PIPER_FILES:
        dest = os.path.join(MODELS_DIR, name)
        if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
            print(f"  {name} already there, skipping.")
            continue
        download(PIPER_BASE + name, dest)

    print("\nAll models ready. Run: python app/server.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
