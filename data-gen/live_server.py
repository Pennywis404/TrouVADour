"""Live demo server: serves the viewer and runs the streaming model word by word.

Usage (from data-gen/):
  uv run python live_server.py --adapter ../adapters/<name>      then open http://127.0.0.1:8765/viewer/

API (JSON):
  POST /api/reset  {"scene_before": ["+ ...", ...]}   -> {"ok": true}
  POST /api/feed   {"word": "towers"}                  -> {"edits": [...], "seconds": 0.21}
Static files are served from the project root, so the viewer and the API share one origin.
"""
import argparse
import json
import threading
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from stream_model import BASE_MODEL, StreamModel

ROOT = Path(__file__).resolve().parent.parent
lock = threading.Lock()  # one model, one conversation at a time


class Handler(SimpleHTTPRequestHandler):
    model: StreamModel = None

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        with lock:
            if self.path == "/api/reset":
                self.model.reset(body.get("scene_before", []))
                return self.reply({"ok": True})
            if self.path == "/api/feed":
                t0 = time.time()
                edits = self.model.feed(str(body.get("word", "")).strip())
                return self.reply({"edits": edits, "seconds": round(time.time() - t0, 3)})
        self.send_error(404)

    def reply(self, data):
        raw = json.dumps(data).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt, *args):  # keep the console for API calls only
        if self.command == "POST":
            super().log_message(fmt, *args)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    print(f"loading {args.model}" + (f" + {args.adapter}" if args.adapter else " (no LoRA)"))
    Handler.model = StreamModel(args.model, args.adapter)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(ROOT)))
    print(f"open http://127.0.0.1:{args.port}/viewer/  (Live mode)")
    server.serve_forever()


if __name__ == "__main__":
    main()
