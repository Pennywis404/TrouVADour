"""Synthetic checks for feature parity and diagnostic shift direction."""
import unittest

import numpy as np

from compare_encoder_features import compare_features


class EncoderFeatureComparisonTests(unittest.TestCase):
    def test_identity_passes_and_prefers_zero_shift(self):
        cached = np.random.default_rng(3).normal(size=(64, 512)).astype(np.float16)
        report = compare_features(cached, cached.copy())
        self.assertEqual(report["shift_scan"]["best_shift_frames"], 0)
        self.assertEqual(report["zero_shift"]["middle"]["rows"], 50)
        self.assertEqual(report["zero_shift"]["full"]["relative_rmse"], 0)
        self.assertAlmostEqual(report["zero_shift"]["full"]["row_cosine_min"], 1)
        self.assertTrue(report["heuristic_screen"]["passed"])

    def test_delayed_online_rows_are_detected_without_mutating_input(self):
        cached = np.random.default_rng(7).normal(size=(64, 512)).astype(np.float32)
        online = np.concatenate([np.zeros((3, 512), dtype=np.float32), cached[:-3]])
        original = online.copy()
        report = compare_features(cached, online)
        self.assertEqual(report["shift_scan"]["best_shift_frames"], 3)
        winning = next(item for item in report["shift_scan"]["comparisons"] if item["shift_frames"] == 3)
        self.assertEqual(winning["middle"]["relative_rmse"], 0)
        self.assertFalse(report["heuristic_screen"]["passed"])
        np.testing.assert_array_equal(online, original)

    def test_invalid_feature_files_are_rejected(self):
        valid = np.ones((32, 512), dtype=np.float32)
        for invalid in [np.zeros((32, 511), dtype=np.float32), np.zeros((0, 512), dtype=np.float32),
                        np.zeros((32, 512), dtype=np.int16), np.full((32, 512), np.nan)]:
            with self.subTest(shape=invalid.shape, dtype=invalid.dtype), self.assertRaises(ValueError):
                compare_features(valid, invalid)

    def test_short_zero_arrays_report_insufficient_shift_core(self):
        array = np.zeros((8, 512), dtype=np.float32)
        report = compare_features(array, array)
        self.assertEqual(report["zero_shift"]["full"]["row_cosine_mean"], 1)
        self.assertEqual(report["zero_shift"]["middle"]["rows"], 0)
        self.assertIsNone(report["shift_scan"]["best_shift_frames"])
        self.assertIsNone(report["heuristic_screen"]["passed"])


if __name__ == "__main__":
    unittest.main()
