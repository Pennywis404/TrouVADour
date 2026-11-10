"""Trace evidence regressions; no model, audio device, browser or network."""
import unittest

from summarize_live import summarize


class TraceSummaryTests(unittest.TestCase):
    def start(self):
        return {"event": "source.start", "timestamp": "2026-11-10T20:00:00+00:00", "elapsed_s": 10, "source": "wav"}

    def result(self, elapsed=12, captured=1):
        return {"event": "model.result", "elapsed_s": elapsed, "captured_s": captured, "post_s": 0.4,
                "result": {"session_id": "take-a", "edits": ["+ house1: house w=6 d=6 floors=1 roof=gable"], "seconds": 0.3}}

    def test_backlogged_prefix_is_not_pre_end_and_missing_viewer_is_unknown(self):
        client = [self.start(), self.result(elapsed=17, captured=1), {"event": "source.end", "reason": "eof"}]
        report = summarize(client, [{"eventName": "session.started", "session_id": "take-a"}], 3)
        self.assertEqual(report["timing"]["first_edit_wall_elapsed_s"], 7)
        self.assertFalse(report["streaming_evidence"]["model_edit_before_audio_end"])
        self.assertEqual(report["streaming_evidence"]["pre_audio_end_edit_results"], 0)
        self.assertIsNone(report["streaming_evidence"]["viewer_edit_ack_before_audio_end"])
        self.assertEqual(report["streaming_evidence"]["render_status"], "unknown")

    def test_matched_ack_proves_application_before_end_not_correctness(self):
        # Derive this timestamp so the fixture does not depend on a hand-converted epoch.
        from datetime import datetime
        start_epoch_ms = datetime.fromisoformat(self.start()["timestamp"]).timestamp() * 1000
        server = [{"eventName": "session.started", "session_id": "take-a", "model": "qwen"},
                  {"eventName": "viewer.applied", "session_id": "take-a", "edit_count": 1,
                   "shown_at_ms": start_epoch_ms + 2500, "warnings": ["unknown reference"]}]
        report = summarize([self.start(), self.result(), {"event": "source.end", "reason": "eof"}], server, 4)
        self.assertTrue(report["streaming_evidence"]["model_edit_before_audio_end"])
        self.assertTrue(report["streaming_evidence"]["viewer_edit_ack_before_audio_end"])
        self.assertEqual(report["timing"]["first_viewer_edit_ack_wall_elapsed_s"], 2.5)
        self.assertEqual(report["streaming_evidence"]["pixel_and_semantic_correctness"], "unverified")
        self.assertEqual(report["counts"]["render_warning_occurrences"], 1)

    def test_wrong_session_ack_is_rejected(self):
        server = [{"eventName": "viewer.applied", "session_id": "take-b", "edit_count": 1, "shown_at_ms": 1}]
        report = summarize([self.start(), self.result()], server, 4)
        self.assertEqual(report["streaming_evidence"]["render_status"], "unknown")
        self.assertTrue(any("session IDs" in message for message in report["missing_evidence"]))

    def test_rendered_geometry_requires_frame_objects_and_draw_calls(self):
        from datetime import datetime
        epoch_ms = datetime.fromisoformat(self.start()["timestamp"]).timestamp() * 1000
        ack = {"eventName": "viewer.applied", "session_id": "take-a", "edit_count": 1,
               "shown_at_ms": epoch_ms + 2500, "rendered_frame": 42, "visible_objects": 1, "draw_calls": 4}
        report = summarize([self.start(), self.result()], [ack], 4, speech_end=3)
        self.assertEqual(report["timing"]["first_rendered_geometry_wall_elapsed_s"], 2.5)
        self.assertTrue(report["streaming_evidence"]["renderer_geometry_before_audio_end"])
        self.assertTrue(report["streaming_evidence"]["renderer_geometry_before_reference_speech_end"])
        self.assertEqual(report["streaming_evidence"]["pre_reference_speech_end_renderer_geometry_acknowledgements"], 1)
        for field in ("rendered_frame", "visible_objects", "draw_calls"):
            with self.subTest(field=field):
                empty = {**ack, field: 0}
                report = summarize([self.start(), self.result()], [empty], 4)
                self.assertIsNone(report["streaming_evidence"]["renderer_geometry_before_audio_end"])

    def test_early_edit_ack_does_not_hide_late_rendered_geometry(self):
        from datetime import datetime
        epoch_ms = datetime.fromisoformat(self.start()["timestamp"]).timestamp() * 1000
        common = {"eventName": "viewer.applied", "session_id": "take-a", "edit_count": 1}
        server = [{**common, "shown_at_ms": epoch_ms + 2500},
                  {**common, "shown_at_ms": epoch_ms + 5000, "rendered_frame": 43,
                   "visible_objects": 1, "draw_calls": 4}]
        report = summarize([self.start(), self.result()], server, 4)
        self.assertTrue(report["streaming_evidence"]["viewer_edit_ack_before_audio_end"])
        self.assertFalse(report["streaming_evidence"]["renderer_geometry_before_audio_end"])

    def test_waits_latency_and_errors_count_once_from_client_results(self):
        result = self.result()
        wait = {"event": "model.result", "elapsed_s": 11, "post_s": 0.2,
                "result": {"edits": [], "seconds": 0.1, "session_id": "take-a"}}
        client = [self.start(), wait, result, {"event": "encoder.chunk", "encode_s": 0.02},
                  {"event": "ctc.revised_committed"}, {"event": "source.error", "error": "RuntimeError"}]
        server = [{"eventName": "model.result", "session_id": "take-a", "edits": [], "seconds": 0.1}]
        report = summarize(client, server)
        self.assertEqual(report["counts"]["model_results"], 2)
        self.assertEqual(report["counts"]["wait_results"], 1)
        self.assertEqual(report["counts"]["ctc_revisions"], 1)
        self.assertEqual(report["counts"]["errors"], 1)
        self.assertEqual(report["timing"]["model"]["mean_s"], 0.2)
        self.assertIsNone(report["streaming_evidence"]["model_edit_before_audio_end"])

    def test_trailing_silence_does_not_count_as_before_reference_speech_end(self):
        from datetime import datetime
        epoch_ms = datetime.fromisoformat(self.start()["timestamp"]).timestamp() * 1000
        ack = {"eventName": "viewer.applied", "session_id": "take-a", "edit_count": 1,
               "shown_at_ms": epoch_ms + 5500, "rendered_frame": 42, "visible_objects": 1, "draw_calls": 4}
        client = [self.start(), self.result(elapsed=15.5), {"event": "source.end", "reason": "eof"}]
        report = summarize(client, [ack], audio_duration=6.2, speech_end=5.2)
        evidence = report["streaming_evidence"]
        self.assertTrue(evidence["model_edit_before_audio_end"])
        self.assertTrue(evidence["renderer_geometry_before_audio_end"])
        self.assertFalse(evidence["model_edit_before_reference_speech_end"])
        self.assertFalse(evidence["viewer_edit_ack_before_reference_speech_end"])
        self.assertFalse(evidence["renderer_geometry_before_reference_speech_end"])
        self.assertEqual(evidence["pre_reference_speech_end_edit_results"], 0)
        self.assertEqual(evidence["pre_reference_speech_end_edit_operations"], 0)
        self.assertEqual(evidence["pre_reference_speech_end_renderer_geometry_acknowledgements"], 0)
        self.assertEqual(report["reference_speech_end_s"], 5.2)
        self.assertEqual(evidence["pixel_and_semantic_correctness"], "unverified")

    def test_missing_reference_deadline_leaves_reference_evidence_unknown(self):
        report = summarize([self.start(), self.result()], [], audio_duration=6.2)
        evidence = report["streaming_evidence"]
        self.assertTrue(evidence["model_edit_before_audio_end"])
        for field in ("model_edit_before_reference_speech_end", "viewer_edit_ack_before_reference_speech_end",
                      "renderer_geometry_before_reference_speech_end", "pre_reference_speech_end_edit_results",
                      "pre_reference_speech_end_renderer_geometry_acknowledgements"):
            with self.subTest(field=field):
                self.assertIsNone(evidence[field])

    def test_reference_counts_actual_edits_and_missing_rendering_stays_unknown(self):
        early, late = self.result(elapsed=12), self.result(elapsed=16)
        early["result"]["edits"].append("commit house1")
        report = summarize([self.start(), early, late], [], audio_duration=6.2, speech_end=5.2)
        evidence = report["streaming_evidence"]
        self.assertTrue(evidence["model_edit_before_reference_speech_end"])
        self.assertEqual(evidence["pre_reference_speech_end_edit_results"], 1)
        self.assertEqual(evidence["pre_reference_speech_end_edit_operations"], 2)
        self.assertIsNone(evidence["renderer_geometry_before_reference_speech_end"])

    def test_all_waits_cannot_succeed_from_preexisting_geometry(self):
        from datetime import datetime
        epoch_ms = datetime.fromisoformat(self.start()["timestamp"]).timestamp() * 1000
        wait = {"event": "model.result", "elapsed_s": 11,
                "result": {"session_id": "take-a", "edits": [], "seconds": 0.1}}
        ack = {"eventName": "viewer.applied", "session_id": "take-a", "edit_count": 0,
               "shown_at_ms": epoch_ms + 1500, "rendered_frame": 42, "visible_objects": 1, "draw_calls": 4}
        report = summarize([self.start(), wait], [ack], audio_duration=6.2, speech_end=5.2)
        evidence = report["streaming_evidence"]
        self.assertFalse(evidence["model_edit_before_reference_speech_end"])
        self.assertEqual(evidence["pre_reference_speech_end_edit_results"], 0)
        self.assertIsNone(evidence["renderer_geometry_before_reference_speech_end"])
        self.assertIsNone(evidence["pre_reference_speech_end_renderer_geometry_acknowledgements"])

    def test_invalid_reference_deadlines_are_rejected(self):
        for speech_end in (-0.1, 6.3, float("nan"), float("inf"), True):
            with self.subTest(speech_end=speech_end), self.assertRaises(ValueError):
                summarize([self.start()], [], audio_duration=6.2, speech_end=speech_end)


if __name__ == "__main__":
    unittest.main()
