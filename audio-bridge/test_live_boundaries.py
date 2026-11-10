"""Regression checks without audio devices, NeMo, MLX or a server."""
import unittest
import importlib.util

from live_boundaries import plan_segments, plan_audio_tail
from boundary_calibration import BoundaryPolicy


class BoundaryTests(unittest.TestCase):
    def test_final_tail_delivers_missing_speech_without_repeating_frames(self):
        self.assertEqual(plan_audio_tail(74, 93), (74, 92))
        self.assertIsNone(plan_audio_tail(92, 93))
        with self.assertRaises(ValueError):
            plan_audio_tail(0, 93)
        with self.assertRaises(ValueError):
            plan_audio_tail(75, 93)
        with self.assertRaises(ValueError):
            plan_audio_tail(94, 93)

    def test_frozen_policy_changes_only_boundaries_and_keeps_cursor_monotone(self):
        words = [{"word": "a", "start_offset": 0, "end_offset": 5},
                 {"word": "house", "start_offset": 5, "end_offset": 9},
                 {"word": "please", "start_offset": 9, "end_offset": 12}]
        policy = BoundaryPolicy(coefficients=(-0.32, 0, 0, 0), candidate="constant")
        got = plan_segments(words, 0, 0, 16, final=True, policy=policy)
        self.assertEqual([(x.word, x.frame_start, x.frame_end) for x in got],
                         [("a", 0, 2), ("house", 2, 6), ("please", 6, 10)])
        raw = plan_segments(words, 0, 0, 16, final=True)
        identity = plan_segments(words, 0, 0, 16, final=True, policy=BoundaryPolicy())
        self.assertEqual(raw, identity)

    def test_chunk_with_many_words_does_not_give_all_frames_to_first(self):
        words = [{"word": w, "end_offset": t} for w, t in [("a", 3), ("yellow", 7), ("house", 12), ("please", 15)]]
        got = plan_segments(words, 0, 0, 18)
        self.assertEqual([(s.word, s.frame_start, s.frame_end) for s in got],
                         [("a", 0, 4), ("yellow", 4, 8), ("house", 8, 14)])
        self.assertAlmostEqual(got[1].audio_end_s, 0.64)
        self.assertLess(got[-1].frame_end, 18)

    def test_last_word_waits_then_eof_releases_it(self):
        words = [{"word": "house", "end_offset": 7}]
        self.assertEqual(plan_segments(words, 0, 0, 12), [])
        got = plan_segments(words, 0, 0, 12, final=True)
        self.assertEqual((got[0].frame_start, got[0].frame_end), (0, 8))

    def test_rounding_matches_training_grid_and_retains_odd_frame(self):
        words = [{"word": "a", "end_offset": 2}, {"word": "tree", "end_offset": 3},
                 {"word": "now", "end_offset": 3}, {"word": "please", "end_offset": 9}]
        got = plan_segments(words, 0, 0, 9, final=True)
        self.assertEqual([(s.frame_start, s.frame_end) for s in got], [(0, 4), (4, 4), (4, 4), (4, 8)])

    def test_next_chunk_never_resends_frames(self):
        words = [{"word": "a", "end_offset": 3}, {"word": "house", "end_offset": 8},
                 {"word": "next", "end_offset": 11}]
        got = plan_segments(words, 1, 4, 12)
        self.assertEqual([(s.index, s.frame_start, s.frame_end) for s in got], [(1, 4, 10)])

    def test_even_last_spike_frame_is_included_in_exclusive_slice(self):
        # The actual NeMo synthetic-logit fixture below emits a at index2, b at6.
        words = [{"word": "a", "end_offset": 2}, {"word": "b", "end_offset": 6}]
        got = plan_segments(words, 0, 0, 10, final=True)
        self.assertEqual([(s.frame_start, s.frame_end) for s in got], [(0, 4), (4, 8)])
        self.assertIn(2, range(got[0].frame_start, got[0].frame_end))
        self.assertIn(6, range(got[1].frame_start, got[1].frame_end))
        self.assertAlmostEqual(got[0].audio_end_s, 0.24)
        self.assertAlmostEqual(got[1].audio_end_s, 0.56)

    def test_initial_frame_zero_and_empty_hypothesis(self):
        self.assertEqual(plan_segments([], 0, 0, 6, final=True), [])
        got = plan_segments([{"word": "a", "end_offset": 0}], 0, 0, 6, final=True)
        self.assertEqual((got[0].frame_start, got[0].frame_end), (0, 2))
        self.assertAlmostEqual(got[0].audio_end_s, 0.08)

    def test_incomplete_projector_pair_waits_until_next_chunk(self):
        words = [{"word": "house", "end_offset": 9}, {"word": "please", "end_offset": 9}]
        self.assertEqual(plan_segments(words, 0, 0, 9), [])
        got = plan_segments(words, 0, 0, 10)
        self.assertEqual((got[0].frame_start, got[0].frame_end), (0, 10))

    def test_bad_timestamps_are_rejected(self):
        for end in [float("nan"), float("inf"), -1]:
            with self.subTest(end=end), self.assertRaises(ValueError):
                plan_segments([{"word": "a", "end_offset": end}], 0, 0, 10, final=True)


@unittest.skipUnless(importlib.util.find_spec("nemo"), "optional installed NeMo decoder needed")
class InstalledNemoOffsetTests(unittest.TestCase):
    def test_synthetic_cpu_logits_establish_inclusive_end_offsets(self):
        # No ASR model, tokenizer, downloads, audio hardware or GPU is involved.
        import torch
        from omegaconf import OmegaConf
        from nemo.collections.asr.parts.submodules.ctc_decoding import CTCDecoding, CTCDecodingConfig

        cfg = OmegaConf.structured(CTCDecodingConfig)
        cfg.compute_timestamps = True
        cfg.ctc_timestamp_type = "word"
        decoder = CTCDecoding(cfg, vocabulary=["a", "b", " "])
        ids = [3, 3, 0, 3, 2, 3, 1, 3, 3]  # blank=3, a at2, separator at4, b at6
        logits = torch.full((1, len(ids), 4), -20.0, device="cpu")
        for index, token in enumerate(ids):
            logits[0, index, token] = 0
        hypothesis = decoder.ctc_decoder_predictions_tensor(
            logits, torch.tensor([len(ids)]), return_hypotheses=True)[0]
        self.assertEqual(hypothesis.text, "a b")
        words = hypothesis.timestamp["word"]
        self.assertEqual([(word["word"], int(word["end_offset"])) for word in words], [("a", 2), ("b", 6)])
        got = plan_segments(words, 0, 0, len(ids), final=True)
        self.assertEqual([(s.frame_start, s.frame_end) for s in got], [(0, 4), (4, 8)])

        for ids, expected in [([0, 3, 3], [("a", 0)]), ([3, 3, 3], [])]:
            with self.subTest(ids=ids):
                logits = torch.full((1, len(ids), 4), -20.0, device="cpu")
                for index, token in enumerate(ids):
                    logits[0, index, token] = 0
                hypothesis = decoder.ctc_decoder_predictions_tensor(
                    logits, torch.tensor([len(ids)]), return_hypotheses=True)[0]
                self.assertEqual([(w["word"], int(w["end_offset"])) for w in hypothesis.timestamp["word"]], expected)


if __name__ == "__main__":
    unittest.main()
