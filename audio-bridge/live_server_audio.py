"""Live demo server for the AUDIO model: serves the viewer, receives encoder frames word by word
(from live_mic.py), runs projector + Qwen + LoRA, and lets the viewer poll the edits.

Usage (from the project root):
  .venv/bin/python audio-bridge/live_server_audio.py [--adapter adapters/audio-build]
  then open http://127.0.0.1:8765/viewer/ , press "live", and run live_mic.py in another terminal.

API (JSON):
  POST /api/reset   {"scene_before": [...]}                  -> {"ok": true, "audio": true}
  POST /api/frames  {"frames": <base64 float16 (n,512)>, "n": n, "word": "towers"}
                                                             -> {"edits": [...], "seconds": 0.2}
  GET  /api/events?since=i                                   -> {"events": [{"word", "edits", "seconds"}, ...]}
"""
import argparse
import base64
import json
import threading
import time
import uuid
from datetime import datetime
from functools import partial
from http.server import HTTPServer, SimpleHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
STACK = 2
lock = threading.Lock()


class LiveTrace:
    """One local JSONL per take, with no raw frame payloads or model weights."""

    def __init__(self, directory, adapter):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.adapter = str(adapter)
        self.session_id = None

    def start(self, scene_before):
        self.session_id = uuid.uuid4().hex[:12]
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.path = self.directory / f"{stamp}-{self.session_id}.jsonl"
        self.write("session.started", model=BASE_MODEL, adapter=self.adapter, scene_before=scene_before)

    def write(self, event_name, **details):
        if self.session_id is None:
            return
        row = {"timeMs": round(time.time() * 1000), "eventName": event_name,
               "session_id": self.session_id, **details}
        with self.path.open("a") as output:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


class Projector(nn.Module):  # same as c4_hear.py / c5_build.py
    def __init__(self, enc_dim, llm_dim):
        super().__init__()
        self.fc1 = nn.Linear(enc_dim * STACK, llm_dim)
        self.fc2 = nn.Linear(llm_dim, llm_dim)

    def __call__(self, frames):
        t = frames.shape[0] // STACK * STACK
        return self.fc2(nn.gelu(self.fc1(frames[:t].reshape(t // STACK, -1))))


class AudioStream:
    """Same streaming format as training (c5_data.py): per word, "|" + new audio vectors + " ->"."""

    def __init__(self, adapter, use_cache=True):
        self.model, self.tok = load(BASE_MODEL, adapter_path=adapter)
        self.proj = Projector(512, self.model.args.hidden_size)
        self.proj.load_weights(str(Path(adapter) / "projector.safetensors"))
        self.embed = self.model.model.embed_tokens
        self.dtype = self.embed(mx.array([0])).dtype
        self.bar = self.embed(mx.array(self.tok.encode("|")))
        self.arrow = self.embed(mx.array(self.tok.encode(" ->")))
        self.use_cache = use_cache
        self.reset([])

    def reset(self, scene_lines):
        scene = "<scene>\n" + "".join(f"{l}\n" for l in scene_lines) + "</scene>\n"
        # Without cache: the whole context is re-read at every word (time grows with the conversation).
        # With cache: only what is new goes through the model; `pending` = context not yet in the cache.
        self.ctx = self.embed(mx.array(self.tok.encode(scene)))
        self.pending = self.ctx
        self.cache = make_prompt_cache(self.model)
        self.frames = np.zeros((0, 512), dtype=np.float32)
        self.vectors_given = 0
        self.events = []
        self.last_generation = None

    def feed(self, frames, word):
        """New encoder frames since the last word, ending with `word`: returns the edits."""
        self.last_generation = None
        self.frames = np.concatenate([self.frames, frames.astype(np.float32)])
        n_vec = len(self.frames) // STACK  # an odd last frame waits for its pair
        new = self.frames[self.vectors_given * STACK: n_vec * STACK]
        self.vectors_given = n_vec
        audio = self.proj(mx.array(new)).astype(self.dtype) if len(new) else self.bar[:0]
        chunk = mx.concatenate([self.pending if self.use_cache else self.ctx, self.bar, audio, self.arrow])
        if self.use_cache:
            kept = self.cache[0].offset + chunk.shape[0]  # cache length once the chunk is read
            steps = generate_step(mx.array([], dtype=mx.uint32), self.model, input_embeddings=chunk,
                                  prompt_cache=self.cache, max_tokens=128)
        else:
            self.ctx = chunk
            steps = generate_step(mx.array([], dtype=mx.uint32), self.model, input_embeddings=chunk, max_tokens=128)
        out = []
        termination_reason = "eos_or_stop"
        for token, _ in steps:
            out.append(token.item() if hasattr(token, "item") else token)
            if "\n" in self.tok.decode(out[-1:]):
                termination_reason = "newline"
                break
        else:
            if len(out) >= 128:
                termination_reason = "max_tokens"
        text = self.tok.decode(out)
        self.last_generation = {
            "raw_text": text,
            "token_count": len(out),
            "termination_reason": termination_reason,
            "semantic_wait": text.split("\n", 1)[0].strip() == "<wait>",
        }
        line = text.split("\n")[0].strip() if "\n" in text else "<wait>"
        edits = [] if line in ("", "<wait>") else [e.strip() for e in line.split(" ; ") if e.strip()]
        answer = self.embed(mx.array(self.tok.encode(" " + (" ; ".join(edits) or "<wait>") + "\n")))
        if self.use_cache:
            # drop the tokens the model generated (the raw answer), keep the canonical one for the next
            # word: the context stays exactly as in training (same as the no-cache path)
            trim_prompt_cache(self.cache, self.cache[0].offset - kept)
            self.pending = answer
        else:
            self.ctx = mx.concatenate([self.ctx, answer])
        return edits


class Handler(SimpleHTTPRequestHandler):
    model: AudioStream = None
    trace: LiveTrace = None

    def do_GET(self):
        url = urlparse(self.path)
        if url.path == "/api/health":
            return self.reply({"ok": True, "audio": True, "mode": "streaming_audio",
                               "model": BASE_MODEL, "words": len(self.model.events),
                               "session_id": self.trace.session_id if self.trace else None})
        if url.path == "/api/events":
            since = int(parse_qs(url.query).get("since", ["0"])[0])
            return self.reply({"events": self.model.events[since:]})
        return super().do_GET()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        with lock:
            if self.path == "/api/reset":
                scene_before = body.get("scene_before", [])
                self.model.reset(scene_before)
                if self.trace:
                    self.trace.start(scene_before)
                return self.reply({"ok": True, "audio": True,
                                   "session_id": self.trace.session_id if self.trace else None})
            if self.path == "/api/frames":
                if self.trace and body.get("session_id") != self.trace.session_id:
                    self.trace.write("model.stale_session", received_session_id=body.get("session_id"))
                    return self.reply({"error": "Scene changed. Stop and restart live_mic.py before continuing."}, status=409)
                t0 = time.time()
                frames = np.frombuffer(base64.b64decode(body["frames"]), dtype=np.float16).reshape(int(body["n"]), 512)
                metadata = {key: body[key] for key in ("source", "audio_end_s", "captured_s", "frame_start",
                                                      "frame_end", "word_index", "is_audio_tail") if key in body}
                event_index = len(self.model.events) + 1
                if self.trace:
                    self.trace.write("model.request", event_index=event_index, word=body.get("word", ""),
                                     frames=len(frames), **metadata)
                try:
                    edits = self.model.feed(frames, body.get("word", ""))
                except Exception as error:
                    if self.trace:
                        self.trace.write("model.error", event_index=event_index, error=str(error))
                    return self.reply({"error": str(error)}, status=500)
                ev = {"word": body.get("word", ""), "edits": edits, "seconds": round(time.time() - t0, 3)}
                generation = getattr(self.model, "last_generation", None)
                if isinstance(generation, dict):
                    ev["generation"] = dict(generation)
                # These describe the input stream; they are never given to the decoder.
                ev.update(metadata)
                ev["frames"] = len(frames)
                ev["received_at"] = t0
                ev["ready_at"] = time.time()
                ev["event_index"] = event_index
                ev["session_id"] = self.trace.session_id if self.trace else None
                self.model.events.append(ev)
                if self.trace:
                    self.trace.write("model.result", **{key: value for key, value in ev.items() if key != "session_id"})
                print(f"{ev['word']:>12} -> {' ; '.join(edits) or '<wait>'}   ({ev['seconds']} s)", flush=True)
                return self.reply(ev)
            if self.path == "/api/rendered":
                if self.trace and body.get("session_id") == self.trace.session_id:
                    self.trace.write("viewer.applied", word_count=body.get("word_count"),
                                     edit_count=body.get("edit_count"), shown_at_ms=body.get("shown_at_ms"),
                                     warnings=body.get("warnings", []), rejected_edits=body.get("rejected_edits", []),
                                     rendered_frame=body.get("rendered_frame"), visible_objects=body.get("visible_objects"),
                                     draw_calls=body.get("draw_calls"), objects=body.get("objects", []))
                return self.reply({"ok": True})
            if self.path == "/api/feed":
                return self.reply({"edits": [], "seconds": 0, "error": "audio server: speak into live_mic.py"})
        self.send_error(404)

    def reply(self, data, status=200):
        raw = json.dumps(data).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def log_message(self, fmt, *args):
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=str(ROOT / "adapters/audio-build"))
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-cache", action="store_true", help="re-read the whole context at every word (old behaviour)")
    ap.add_argument("--trace-dir", default=str(ROOT / "data/runs/live"), help="local JSONL traces, one per reset/take")
    args = ap.parse_args()
    print(f"loading {BASE_MODEL} + {args.adapter} (audio, {'no cache' if args.no_cache else 'KV cache'})")
    Handler.model = AudioStream(args.adapter, use_cache=not args.no_cache)
    Handler.trace = LiveTrace(args.trace_dir, args.adapter)
    Handler.trace.start([])
    server = HTTPServer(  # one thread: MLX runs only in the thread that loaded the model
        ("127.0.0.1", args.port), partial(Handler, directory=str(ROOT)))
    print(f"open http://127.0.0.1:{args.port}/viewer/ , press 'live', then run live_mic.py")
    print(f"traces: {Path(args.trace_dir).resolve()} (one file per take)")
    server.serve_forever()


if __name__ == "__main__":
    main()
