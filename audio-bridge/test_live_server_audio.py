"""HTTP contract checks with a fake decoder; no model download or generation."""
import base64
import json
import threading
import unittest
import urllib.request
import urllib.error
from functools import partial
from http.server import HTTPServer
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import live_server_audio as server_audio
from live_server_audio import AudioStream, Handler, LiveTrace


class FakeStream:
    def reset(self, scene_lines):
        self.events = []
        self.scene = scene_lines

    def feed(self, frames, word):
        self.last_frames = frames.copy()
        return ["+ house: house color=yellow"] if word == "house" else []


class StreamHTTPTest(unittest.TestCase):
    def test_frames_reach_decoder_and_metadata_reaches_viewer(self):
        with TemporaryDirectory() as directory:
            model = FakeStream()
            model.reset([])
            trace = LiveTrace(directory, "fake-adapter")
            trace.start([])
            handler = type("TestHandler", (Handler,), {"model": model, "trace": trace})
            server = HTTPServer(("127.0.0.1", 0), partial(handler, directory=directory))
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            base = f"http://127.0.0.1:{server.server_port}"

            def request(path, body=None):
                raw = None if body is None else json.dumps(body).encode()
                req = urllib.request.Request(base + path, data=raw,
                                             headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=5) as response:
                    return json.load(response)

            try:
                self.assertEqual(request("/api/health")["mode"], "streaming_audio")
                session = request("/api/reset", {"scene_before": []})
                frames = np.arange(1024, dtype=np.float16).reshape(2, 512)
                result = request("/api/frames", {
                    "frames": base64.b64encode(frames.tobytes()).decode(), "n": 2,
                    "word": "house", "source": "wav", "audio_end_s": 1.6, "captured_s": 2.1,
                    "session_id": session["session_id"],
                })
                np.testing.assert_array_equal(model.last_frames, frames)
                self.assertEqual(result["edits"], ["+ house: house color=yellow"])
                self.assertEqual(result["frames"], 2)
                self.assertEqual(result["source"], "wav")
                self.assertEqual(result["audio_end_s"], 1.6)
                self.assertEqual(result["captured_s"], 2.1)
                self.assertNotIn("generation", result)  # Older/fake decoders need no new attribute.
                events = request("/api/events?since=0")["events"]
                self.assertEqual(events, [result])
                self.assertEqual(request("/api/events?since=1")["events"], [])
                self.assertEqual(request("/api/health")["words"], 1)
                request("/api/rendered", {"session_id": result["session_id"], "word_count": 1,
                                          "edit_count": 1, "shown_at_ms": 123, "warnings": [],
                                          "rendered_frame": 42, "visible_objects": 1, "draw_calls": 4,
                                          "objects": [{"id": "house", "brick": "house"}]})
                rows = [json.loads(line) for line in trace.path.read_text().splitlines()]
                self.assertEqual([row["eventName"] for row in rows],
                                 ["session.started", "model.request", "model.result", "viewer.applied"])
                self.assertEqual(rows[1]["frames"], 2)
                self.assertEqual(rows[-1]["rendered_frame"], 42)
                self.assertEqual(rows[-1]["visible_objects"], 1)
                self.assertEqual(rows[-1]["objects"], [{"id": "house", "brick": "house"}])
                self.assertNotIn(base64.b64encode(frames.tobytes()).decode(), trace.path.read_text())
                model.last_generation = {"raw_text": " <wait>\n", "token_count": 3,
                                         "termination_reason": "newline", "semantic_wait": True}
                observed = request("/api/frames", {
                    "frames": "", "n": 0, "word": "", "is_audio_tail": True,
                    "session_id": session["session_id"],
                })
                self.assertEqual(observed["generation"], model.last_generation)
                self.assertIs(observed["is_audio_tail"], True)
                rows = [json.loads(line) for line in trace.path.read_text().splitlines()]
                self.assertEqual(rows[-1]["eventName"], "model.result")
                self.assertEqual(rows[-1]["generation"], model.last_generation)
                self.assertIs(rows[-1]["is_audio_tail"], True)
                request("/api/reset", {"scene_before": ["+ base: box"]})
                self.assertEqual(request("/api/events?since=0")["events"], [])
                self.assertEqual(model.scene, ["+ base: box"])
                with self.assertRaises(urllib.error.HTTPError) as stale:
                    request("/api/frames", {"session_id": session["session_id"]})
                self.assertEqual(stale.exception.code, 409)
                self.assertEqual(request("/api/events?since=0")["events"], [])
            finally:
                server.shutdown()
                thread.join(timeout=5)
                server.server_close()


class GenerationObservationTest(unittest.TestCase):
    """Exercise the real feed/reset code with NumPy and a predetermined token iterator."""

    @staticmethod
    def stream():
        stream = AudioStream.__new__(AudioStream)
        stream.model = object()
        stream.tok = SimpleNamespace(encode=lambda text: list(map(ord, text)),
                                     decode=lambda tokens: "".join(map(chr, tokens)))
        stream.embed = lambda ids: np.asarray(ids, dtype=np.float32).reshape(-1, 1)
        stream.dtype = np.float32
        stream.bar = stream.arrow = np.zeros((1, 1), dtype=np.float32)
        stream.use_cache = False
        stream.ctx = np.zeros((0, 1), dtype=np.float32)
        stream.frames = np.zeros((0, 512), dtype=np.float32)
        stream.vectors_given = 0
        return stream

    def test_raw_wait_edit_truncation_and_short_stop_keep_canonical_outputs(self):
        cases = [
            (" <wait>\n", "newline", True, []),
            (" + tree1: tree h=4\n", "newline", False, ["+ tree1: tree h=4"]),
            (" <wait>", "eos_or_stop", True, []),
            (" + tree1: tree h=4", "eos_or_stop", False, []),
            ("+ tree1: tree " + "x" * 115, "max_tokens", False, []),
            ("", "eos_or_stop", False, []),
        ]
        fake_mx = SimpleNamespace(array=np.array, concatenate=np.concatenate, uint32=np.uint32)
        for raw, reason, semantic_wait, edits in cases:
            with self.subTest(reason=reason, raw=raw):
                stream = self.stream()
                tokens = list(map(ord, raw))
                with patch.object(server_audio, "mx", fake_mx), patch.object(
                        server_audio, "generate_step", return_value=iter((token, None) for token in tokens)):
                    actual = stream.feed(np.zeros((0, 512), dtype=np.float16), "label-only")
                self.assertEqual(actual, edits)
                self.assertEqual(stream.last_generation, {
                    "raw_text": raw, "token_count": len(tokens),
                    "termination_reason": reason, "semantic_wait": semantic_wait,
                })

    def test_reset_clears_previous_generation(self):
        stream = self.stream()
        stream.last_generation = {"raw_text": "stale"}
        with patch.object(server_audio, "mx", SimpleNamespace(array=np.array)), patch.object(
                server_audio, "make_prompt_cache", return_value=[]):
            stream.reset([])
        self.assertIsNone(stream.last_generation)
        self.assertEqual(stream.events, [])


if __name__ == "__main__":
    unittest.main()
