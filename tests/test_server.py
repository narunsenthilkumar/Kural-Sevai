"""Live server smoke test — real HTTP server, real SQLite, no models.

The voice endpoints are verified up to the models boundary: without the
downloaded models they must return a clear 503, not crash. Live model
behaviour (faster-whisper base + Piper) was verified separately on real
Tamil audio, not here.
"""
import json
import os
import sys
import threading
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))

import pytest

import server as srv


@pytest.fixture
def live(tmp_path_factory, monkeypatch):
    tmp = tmp_path_factory.mktemp("srv")
    srv.DB_PATH = str(tmp / "test.db")
    # Point the engine at an empty models dir, so these tests pass
    # whether or not the real ~205 MB models were downloaded here.
    monkeypatch.setattr(srv.voice, "WHISPER_DIR", str(tmp / "fw"))
    monkeypatch.setattr(srv.voice, "PIPER_ONNX", str(tmp / "voice.onnx"))
    httpd = srv.ThreadingHTTPServer(("127.0.0.1", 0), srv.Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    yield base
    httpd.shutdown()
    httpd.server_close()


def _get(base, path):
    try:
        with urllib.request.urlopen(base + path) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def _post(base, path, obj=None, raw=None, ctype="application/json"):
    data = raw if raw is not None else json.dumps(obj or {}).encode()
    req = urllib.request.Request(base + path, data=data, method="POST",
                                 headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


def test_homepage_is_new_design_no_browser_speech(live):
    status, body = _get(live, "/")
    assert status == 200
    assert "குரல் சேவை" in body
    assert "Local AI" in body
    assert "Sarvam" not in body
    assert "webkitSpeechRecognition" not in body
    assert "speechSynthesis" not in body
    assert "MediaRecorder" not in body
    assert "encodeWav" in body  # WAV recorder, not MediaRecorder


def test_officials_page(live):
    status, body = _get(live, "/officials")
    assert status == 200
    assert "அதிகாரிகள்" in body


def test_health_reports_local_engine_and_missing_models(live):
    status, body = _get(live, "/api/health")
    assert status == 200
    data = json.loads(body)
    assert data["ok"] is True
    assert data["engine"] == "local"
    assert data["models_ok"] is False
    assert data["stt_model"] == "faster-whisper base (int8, CPU)"
    assert data["tts_model"] == "piper ta_IN-rasa_female-medium"
    assert isinstance(data["missing"], list) and len(data["missing"]) == 2


def test_full_complaint_flow_by_text(live):
    status, d = _post(live, "/api/complaints",
                      {"text": "En theruvula street light velai seiyala"})
    assert status == 200 and d["understood"] is True
    assert d["problem"] == "streetlight"
    status, d2 = _post(live, "/api/complaints/confirm",
                       {"text": "aamaam", "problem": d["problem"],
                        "problem_tamil": d["problem_tamil"],
                        "place": d["place"]})
    assert status == 200 and d2["filed"] is True
    assert d2["ticket"] == "KS-2026-1042"
    status, body = _get(live, "/api/complaints/KS-2026-1042")
    assert status == 200
    st = json.loads(body)
    assert st["status"] == "Received"
    assert st["status_tamil"] == "பெறப்பட்டது"
    status, d3 = _post(live, "/api/complaints/KS-2026-1042/reopen", {})
    assert status == 200 and "திறந்தாச்சு" in d3["spoken"]
    status, _ = _get(live, "/api/complaints/KS-2026-9999")
    assert status == 404


def test_officials_api(live):
    status, body = _get(live, "/api/officials")
    assert status == 200
    assert len(json.loads(body)["officials"]) >= 2


def _voice_body(draft=None):
    boundary = "----test-boundary"
    parts = [
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="audio"; filename="c.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n",
    ]
    payload = "".join(parts).encode() + b"fake-wav-bytes"
    if draft is not None:
        payload += (
            f"\r\n--{boundary}\r\n"
            'Content-Disposition: form-data; name="draft"\r\n\r\n'
            + json.dumps(draft)
        ).encode()
    payload += f"\r\n--{boundary}--\r\n".encode()
    return payload, f"multipart/form-data; boundary={boundary}"


def test_voice_flow_with_mocked_local_voice(live, monkeypatch):
    monkeypatch.setattr(srv.voice, "configured", lambda: True)
    # The merged form Whisper base actually produced for the demo line
    # ("தெருவிலக்கு" — lla heard as la) must still file the ticket.
    monkeypatch.setattr(srv.voice, "transcribe",
                        lambda *a, **k: "என் தெருவில் தெருவிலக்கு வேலை செய்யவில்லை")
    monkeypatch.setattr(srv.voice, "speak",
                        lambda text: (b"fake-wav-bytes", "audio/wav"))
    body, ctype = _voice_body()
    status, d = _post(live, "/api/voice", raw=body, ctype=ctype)
    assert status == 200
    assert d["transcript"].startswith("என் தெருவில்")
    assert d["understood"] is True
    assert d["draft"] is not None
    assert d["audio_b64"] is not None
    assert d["audio_mime"] == "audio/wav"
    # second voice turn confirms and files the ticket
    monkeypatch.setattr(srv.voice, "transcribe", lambda *a, **k: "ஆமாம்")
    body, ctype = _voice_body(draft=d["draft"])
    status, d2 = _post(live, "/api/voice", raw=body, ctype=ctype)
    assert status == 200
    assert d2["filed"] is True
    assert d2["ticket"] == "KS-2026-1042"
    assert d2["audio_b64"] is not None


def test_voice_and_speak_without_models_return_clear_503(live):
    boundary = "----test-boundary"
    payload = (
        f"--{boundary}\r\n"
        'Content-Disposition: form-data; name="audio"; filename="c.wav"\r\n'
        "Content-Type: audio/wav\r\n\r\n"
    ).encode() + b"fake-wav" + f"\r\n--{boundary}--\r\n".encode()
    status, d = _post(live, "/api/voice", raw=payload,
                      ctype=f"multipart/form-data; boundary={boundary}")
    assert status == 503
    assert d["error"] == "models_missing"
    assert "setup_models" in d["spoken"]
    status, d = _post(live, "/api/speak", {"text": "வணக்கம்"})
    assert status == 503
    assert d["error"] == "models_missing"
