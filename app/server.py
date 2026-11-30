"""Kural Sevai v3 server — Python standard library for the web layer.

Voice path (fully local, no API keys, no internet after setup):
  browser records 16kHz mono WAV (Web Audio API) -> POST /api/voice
  -> faster-whisper base STT (Tamil) -> complaint logic
  -> Piper Tamil TTS -> WAV back to the browser to play.
Models live in models/ (see setup_models.py). The browser never sees
any key, because there is none.

Text path (for testing and for the Status/Reopen buttons):
  POST /api/complaints {text} / POST /api/complaints/confirm
  GET  /api/complaints/<ticket> / POST /api/complaints/<ticket>/reopen
  POST /api/speak {text} -> TTS audio for a reply.
"""
import base64
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote, urlparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import logic
import voice

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data")
DB_PATH = os.path.join(DATA_DIR, "kural-sevai.db")
STATIC_DIR = os.path.join(ROOT, "static")


os.makedirs(DATA_DIR, exist_ok=True)

MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript",
    ".css": "text/css",
    ".json": "application/json",
    ".png": "image/png",
    ".jpg": "image/jpeg",
}

MAX_AUDIO_BYTES = 5 * 1024 * 1024


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    # ---------- helpers ----------
    def log_message(self, fmt, *args):  # keep logs short
        sys.stderr.write("kural-sevai: " + fmt % args + "\n")

    def send_json(self, status, obj):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_file(self, path, mime):
        try:
            with open(path, "rb") as f:
                body = f.read()
        except FileNotFoundError:
            self.send_json(404, {"error": "not found"})
            return
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        try:
            return json.loads(raw.decode("utf-8")) if raw else {}
        except json.JSONDecodeError:
            return {}

    def read_multipart(self):
        """Return (fields dict, files dict) for multipart/form-data."""
        ctype = self.headers.get("Content-Type", "")
        if "boundary=" not in ctype:
            return {}, {}
        boundary = ctype.split("boundary=", 1)[1].strip().strip('"')
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        fields, files = {}, {}
        for part in raw.split(b"--" + boundary.encode()):
            if b"\r\n\r\n" not in part:
                continue
            head, body = part.split(b"\r\n\r\n", 1)
            if body.endswith(b"\r\n"):
                body = body[:-2]
            if body.endswith(b"--"):
                body = body[:-2]
            head_text = head.decode("utf-8", "replace")
            name = None
            filename = None
            for line in head_text.split("\r\n"):
                if "Content-Disposition" in line:
                    for chunk in line.split(";"):
                        chunk = chunk.strip()
                        if chunk.startswith("name="):
                            name = chunk[5:].strip('"')
                        elif chunk.startswith("filename="):
                            filename = chunk[9:].strip('"')
            if not name:
                continue
            if filename:
                files[name] = {"filename": filename, "data": body}
            else:
                fields[name] = body.decode("utf-8", "replace")
        return fields, files

    def tts_or_none(self, text):
        """Return (audio_b64, mime) or (None, None) when TTS is unavailable."""
        if not voice.configured():
            return None, None
        try:
            audio, mime = voice.speak(text)
            return base64.b64encode(audio).decode(), mime
        except Exception as err:  # TTS must never break the text reply
            self.log_message("TTS failed: %s", err)
            return None, None

    # ---------- GET ----------
    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path in ("/", "/index.html"):
            self.send_file(os.path.join(STATIC_DIR, "index.html"),
                           MIME[".html"])
        elif path == "/officials":
            self.send_file(os.path.join(STATIC_DIR, "officials.html"),
                           MIME[".html"])
        elif path == "/api/health":
            self.send_json(200, {
                "ok": True,
                "engine": "local",
                "stt_model": voice.STT_MODEL,
                "tts_model": voice.TTS_MODEL,
                "models_ok": voice.configured(),
                "missing": voice.missing(),
            })
        elif path == "/api/officials":
            self.send_json(200, {"officials": logic.list_officials()})
        elif path.startswith("/api/complaints/"):
            ticket = path.rsplit("/", 1)[-1]
            con = logic.init_db(DB_PATH)
            try:
                st = logic.get_status(con, ticket)
            finally:
                con.close()
            if st is None:
                self.send_json(404, {"error": "ticket not found"})
            else:
                self.send_json(200, st)
        elif path.startswith("/static/"):
            name = path[len("/static/"):]
            ext = os.path.splitext(name)[1]
            self.send_file(os.path.join(STATIC_DIR, name),
                           MIME.get(ext, "application/octet-stream"))
        else:
            self.send_json(404, {"error": "not found"})

    # ---------- POST ----------
    def do_POST(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        if path == "/api/voice":
            self.handle_voice()
        elif path == "/api/speak":
            body = self.read_json()
            text = (body.get("text") or "").strip()
            if not text:
                self.send_json(400, {"error": "text is required"})
                return
            if not voice.configured():
                self.send_json(503, {"error": "models_missing",
                                     "spoken": logic.MODELS_MISSING})
                return
            try:
                audio, mime = voice.speak(text)
            except voice.VoiceError as err:
                self.send_json(502, {"error": "tts_failed",
                                     "spoken": f"குரல் உருவாக்க முடியவில்லை: {err.message}"})
                return
            self.send_json(200, {"audio_b64": base64.b64encode(audio).decode(),
                                 "audio_mime": mime})
        elif path == "/api/complaints":
            body = self.read_json()
            result = logic.understand(body.get("text", ""))
            self.send_json(200, result)
        elif path == "/api/complaints/confirm":
            body = self.read_json()
            draft = {"problem": body.get("problem", ""),
                     "problem_tamil": body.get("problem_tamil", ""),
                     "place": body.get("place", "")}
            result = logic.confirm_reply(body.get("text", ""), draft)
            if result.get("filed"):
                con = logic.init_db(DB_PATH)
                try:
                    result = logic.file_complaint(con, draft)
                finally:
                    con.close()
            self.send_json(200, result)
        elif path.startswith("/api/complaints/") and path.endswith("/reopen"):
            ticket = path.split("/")[3]
            con = logic.init_db(DB_PATH)
            try:
                result = logic.reopen(con, ticket)
            finally:
                con.close()
            if result is None:
                self.send_json(404, {"error": "ticket not found"})
            else:
                self.send_json(200, result)
        else:
            self.send_json(404, {"error": "not found"})

    def handle_voice(self):
        fields, files = self.read_multipart()
        audio = files.get("audio")
        if not audio or not audio["data"]:
            self.send_json(400, {"error": "audio is required",
                                 "spoken": logic.NOT_HEARD})
            return
        if len(audio["data"]) > MAX_AUDIO_BYTES:
            self.send_json(400, {"error": "audio too long",
                                 "spoken": "பதிவு மிக நீளமாக இருக்கிறது. "
                                           "சுருக்கமாகச் சொல்லுங்கள்."})
            return
        if not voice.configured():
            self.send_json(503, {"error": "models_missing",
                                 "spoken": logic.MODELS_MISSING})
            return
        try:
            transcript = voice.transcribe(audio["data"])
        except voice.VoiceError as err:
            self.send_json(502, {"error": "stt_failed",
                                 "spoken": f"கேட்க முடியவில்லை: {err.message}"})
            return
        draft = None
        if fields.get("draft"):
            try:
                draft = json.loads(fields["draft"])
            except json.JSONDecodeError:
                draft = None
        if draft:
            result = logic.confirm_reply(transcript, draft)
            if result.get("filed"):
                con = logic.init_db(DB_PATH)
                try:
                    result = logic.file_complaint(con, draft)
                finally:
                    con.close()
            result["transcript"] = transcript
            result["draft"] = None
        else:
            result = logic.understand(transcript)
            result["transcript"] = transcript
            # Send the draft back as a plain dict — never the result itself
            # (a self-reference breaks json.dumps with a circular error).
            if result.get("understood"):
                result["draft"] = {
                    "problem": result["problem"],
                    "problem_tamil": result["problem_tamil"],
                    "place": result["place"],
                }
            else:
                result["draft"] = None
        spoken = result.get("spoken", "")
        audio_b64, mime = self.tts_or_none(spoken) if spoken else (None, None)
        result["audio_b64"] = audio_b64
        result["audio_mime"] = mime
        self.send_json(200, result)


def main():
    port = int(os.environ.get("APP_PORT", "8000"))
    warm = voice.warm_up()
    print(f"Kural Sevai v3 on http://localhost:{port} "
          f"(local voice: STT {'ready' if warm['stt'] else 'MISSING'} / "
          f"TTS {'ready' if warm['tts'] else 'MISSING'})", flush=True)
    for err in warm["errors"]:
        print(f"Kural Sevai v3: {err}", flush=True)
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
