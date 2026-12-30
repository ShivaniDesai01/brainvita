"""BrainVita local-only research interface. Uses the existing locked backend."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit
from datetime import datetime, timezone
import argparse
import json
import re
import secrets
import sqlite3
import threading
import time
from collections import OrderedDict

ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "brainvita_web"
DB = ROOT / "results/app_records/records.sqlite3"
MAX_BYTES = 16 * 1024 * 1024
STATIC_FILES = {"/": ("index.html", "text/html; charset=utf-8"),
                "/style.css": ("style.css", "text/css; charset=utf-8"),
                "/app.js": ("app.js", "application/javascript; charset=utf-8")}

class ApiError(Exception):
    def __init__(self, status, code, message):
        super().__init__(message)
        self.status, self.code, self.message = status, code, message

class App:
    def __init__(self, engine, input_error, db):
        self.engine, self.input_error, self.db = engine, input_error, Path(db)
        self.db.parent.mkdir(parents=True, exist_ok=True)
        self.pending = OrderedDict()
        self.lock = threading.Lock()
        self.inference = threading.BoundedSemaphore(1)
        with self.connection() as con:
            con.execute("""CREATE TABLE IF NOT EXISTS records (
                id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL,
                case_label TEXT NOT NULL, predicted_class TEXT NOT NULL,
                tumor_flag INTEGER NOT NULL, tumor_probability REAL NOT NULL,
                model_name TEXT NOT NULL, configuration_sha256 TEXT NOT NULL)""")
    def connection(self):
        con = sqlite3.connect(self.db, timeout=5)
        con.row_factory = sqlite3.Row
        return con
    def expire(self):
        now = time.monotonic()
        for k in list(self.pending):
            if self.pending[k][0] < now:
                del self.pending[k]
    def predict(self, data, explain):
        if not self.inference.acquire(blocking=False):
            raise ApiError(429, "busy", "A scan is already running. Please try again shortly.")
        try:
            result = self.engine.predict_bytes(data, include_explanation=explain, include_preview=True)
        except self.input_error as exc:
            raise ApiError(422, exc.code, exc.message) from exc
        finally:
            self.inference.release()
        q, m = result["prediction"], result["model"]
        key = secrets.token_urlsafe(24)
        with self.lock:
            self.expire()
            self.pending[key] = (time.monotonic()+1800, (
                q["class"], int(q["tumor_flag"]), float(q["calibrated_tumor_probability"]),
                m["model_name"], m["configuration_sha256"]))
            while len(self.pending) > 32:
                self.pending.popitem(last=False)
        result["result_id"] = key
        return result
    def save(self, body):
        label, key = body.get("case_label"), body.get("result_id")
        if not isinstance(label, str) or not 1 <= len(label.strip()) <= 64 or any(ord(c)<32 for c in label):
            raise ApiError(400, "invalid_label", "Enter a case label of 1–64 characters.")
        if not isinstance(key, str):
            raise ApiError(400, "invalid_result", "Run a scan before saving.")
        with self.lock:
            self.expire()
            if key not in self.pending:
                raise ApiError(409, "expired_result", "This result was saved or expired. Scan again to save a new record.")
            fields = self.pending[key][1]
            with self.connection() as con:
                c = con.execute("""INSERT INTO records
                 (created_at,case_label,predicted_class,tumor_flag,tumor_probability,model_name,configuration_sha256)
                 VALUES (?,?,?,?,?,?,?)""", (datetime.now(timezone.utc).isoformat(timespec="seconds"), label.strip(), *fields))
                rid = c.lastrowid
            del self.pending[key]
        return {"id": rid}
    def records(self):
        with self.connection() as con:
            return [dict(r) for r in con.execute("SELECT * FROM records ORDER BY id DESC")]
    def delete(self, rid):
        with self.connection() as con:
            if not con.execute("DELETE FROM records WHERE id=?", (rid,)).rowcount:
                raise ApiError(404, "record_not_found", "Record no longer exists.")
        return {"deleted": rid}

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    def setup(self):
        super().setup()
        self.connection.settimeout(30)
    def log_message(self, fmt, *args):
        # Don't log labels, uploaded bytes, or request query parameters.
        return
    @property
    def app(self):
        return self.server.app
    def headers_common(self, status, ctype, length):
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; img-src 'self' blob: data:; script-src 'self'; style-src 'self' 'unsafe-inline'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'")
        self.end_headers()
    def reply(self, obj, status=200):
        b = json.dumps(obj, ensure_ascii=False, allow_nan=False).encode()
        self.headers_common(status, "application/json; charset=utf-8", len(b))
        self.wfile.write(b)
    def guarded(self, method):
        try:
            hosts = {f"localhost:{self.server.server_port}", f"127.0.0.1:{self.server.server_port}"}
            host = self.headers.get("Host", "")
            if host not in hosts:
                raise ApiError(403, "invalid_host", "Use the local BrainVita address.")
            if method != "GET":
                if self.headers.get("X-BrainVita-Request") != "1" or self.headers.get("Origin", "") not in ("", f"http://{host}"):
                    raise ApiError(403, "request_rejected", "Request must originate from the local app.")
            u = urlsplit(self.path)
            if method == "GET" and u.path in STATIC_FILES:
                file, ctype = STATIC_FILES[u.path]
                b = (STATIC / file).read_bytes()
                self.headers_common(200, ctype, len(b))
                self.wfile.write(b)
            elif method == "GET" and u.path == "/api/status":
                self.reply({"ready": True, "model": self.app.engine.metadata()})
            elif method == "GET" and u.path == "/api/records":
                self.reply({"records": self.app.records()})
            elif method == "POST" and u.path == "/api/predict":
                if self.headers.get_content_type() != "application/octet-stream":
                    raise ApiError(415, "unsupported_request", "Send encoded image bytes.")
                if u.query not in ("explain=0", "explain=1"):
                    raise ApiError(400, "invalid_option", "Choose whether to generate an explanation.")
                self.reply(self.app.predict(self.read_body(MAX_BYTES), u.query=="explain=1"))
            elif method == "POST" and u.path == "/api/records":
                if self.headers.get_content_type() != "application/json":
                    raise ApiError(415, "unsupported_request", "Expected JSON.")
                try:
                    body = json.loads(self.read_body(4096))
                    if not isinstance(body, dict): raise ValueError()
                except (UnicodeError, ValueError):
                    raise ApiError(400, "invalid_json", "Invalid record details.")
                self.reply(self.app.save(body), 201)
            elif method == "DELETE" and re.fullmatch(r"/api/records/[1-9][0-9]{0,14}", u.path):
                self.reply(self.app.delete(int(u.path.rsplit("/",1)[-1])))
            else:
                raise ApiError(404, "not_found", "Page not found.")
        except ApiError as exc:
            self.reply({"error":{"code":exc.code,"message":exc.message}}, exc.status)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            print("BrainVita request failed:", type(exc).__name__, flush=True)
            self.reply({"error":{"code":"server_error","message":"Request failed. Check the local server terminal; no valid result was returned."}}, 500)
    def read_body(self, limit):
        if self.headers.get("Transfer-Encoding"):
            raise ApiError(400, "unsupported_request", "Chunked transfers are not supported.")
        val = self.headers.get("Content-Length","")
        if not re.fullmatch(r"[0-9]{1,10}",val):
            raise ApiError(411, "missing_length", "Invalid or missing request length.")
        n = int(val)
        if n > limit: raise ApiError(413, "file_too_large", "Request exceeds the maximum allowed size.")
        if n == 0: raise ApiError(400, "empty_file", "Select a nonempty file.")
        data = self.rfile.read(n)
        if len(data) != n: raise ApiError(400, "incomplete_request", "Incomplete upload.")
        return data
    def do_GET(self): self.guarded("GET")
    def do_POST(self): self.guarded("POST")
    def do_DELETE(self): self.guarded("DELETE")

def make_server(app, port=8765):
    server = ThreadingHTTPServer(("127.0.0.1",port), Handler)
    server.app = app
    return server

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port",type=int,default=8765)
    parser.add_argument("--self-test",action="store_true",help="Run synthetic web/API tests without loading the model")
    args=parser.parse_args()
    if args.self_test:
        from test_brainvita_web import run_tests
        run_tests()
        return
    from brainvita_backend import BrainVitaEngine, InputValidationError
    print("Loading and verifying locked BrainVita backend...", flush=True)
    app=App(BrainVitaEngine(),InputValidationError,DB)
    with make_server(app,args.port) as server:
        print(f"BrainVita is ready: http://127.0.0.1:{server.server_port}/", flush=True)
        print("Local research demonstration only. Press Ctrl+C to stop.",flush=True)
        try: server.serve_forever()
        except KeyboardInterrupt: print("\nServer stopped.")

if __name__=="__main__": main()
