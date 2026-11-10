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

import numpy as np

from live_server_audio import Handler, LiveTrace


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


if __name__ == "__main__":
    unittest.main()
