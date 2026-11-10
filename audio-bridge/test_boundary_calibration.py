"""Pure timing-policy checks; no model, audio device or dataset is required."""
import json
import math
from pathlib import Path
import tempfile
import unittest

from boundary_calibration import BoundaryPolicy, corrected_end_s, feature_vector, load_policy, projector_frame_end


class BoundaryCalibrationTests(unittest.TestCase):
    def test_projector_grid_is_stable_at_float_ties(self):
        self.assertEqual(projector_frame_end(0.8 - 0.32), 6)
        for end in range(100):
            self.assertEqual(projector_frame_end((end + 1) * 0.08), math.ceil((end + 1) / 2) * 2)

    def test_raw_policy_retains_inclusive_emission_endpoint(self):
        entry = {"start_offset": 2, "end_offset": 6}
        self.assertAlmostEqual(corrected_end_s(entry, 1, False, BoundaryPolicy()), 0.56)

    def test_constant_policy_applies_fitted_shift(self):
        policy = BoundaryPolicy(coefficients=(-0.32, 0, 0, 0), candidate="constant")
        self.assertAlmostEqual(corrected_end_s({"start_offset": 5, "end_offset": 9}, 2, False, policy), 0.48)

    def test_first_and_known_final_word_flags_are_separate(self):
        entry = {"start_offset": 5, "end_offset": 9}
        self.assertEqual(feature_vector(entry, 0, False), (1.0, 0.4, 1.0, 0.0))
        self.assertEqual(feature_vector(entry, 3, True), (1.0, 0.4, 0.0, 1.0))
        policy = BoundaryPolicy(coefficients=(0, 0, -0.1, 0.2), candidate="linear")
        self.assertAlmostEqual(corrected_end_s(entry, 0, False, policy), 0.7)
        self.assertAlmostEqual(corrected_end_s(entry, 3, True, policy), 1.0)

    def test_feature_span_is_clipped(self):
        self.assertEqual(feature_vector({"start_offset": 0, "end_offset": 100}, 1, False)[1], 2.0)
        self.assertEqual(feature_vector({"start_offset": 9, "end_offset": 2}, 1, False)[1], 0.0)

    def test_correction_and_nonnegative_endpoint_are_clipped(self):
        entry = {"start_offset": 5, "end_offset": 9}
        for weight, expected in [(20, 1.6), (-20, 0.0)]:
            with self.subTest(weight=weight):
                policy = BoundaryPolicy(coefficients=(weight, 0, 0, 0), candidate="constant")
                self.assertAlmostEqual(corrected_end_s(entry, 1, False, policy), expected)
        policy = BoundaryPolicy(coefficients=(-0.32, 0, 0, 0), candidate="constant")
        self.assertEqual(corrected_end_s({"start_offset": 0, "end_offset": 0}, 0, False, policy), 0.0)

    def test_policy_json_loads_runtime_fields_only(self):
        payload = {"schema_version": 1, "frame_s": 0.08, "stack": 2,
                   "candidate": "constant", "coefficients": [-0.32, 0, 0, 0],
                   "provenance": {"description": "fit on training material"}}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            path.write_text(json.dumps(payload))
            policy = load_policy(path)
        self.assertEqual(policy.coefficients, (-0.32, 0.0, 0.0, 0.0))
        self.assertFalse(hasattr(policy, "provenance"))

    def test_malformed_and_nonfinite_policies_are_rejected(self):
        base = {"schema_version": 1, "frame_s": 0.08, "stack": 2,
                "candidate": "linear", "coefficients": [0, 0, 0, 0]}
        mutations = [{"schema_version": 2}, {"schema_version": True}, {"schema_version": 1.0},
                     {"frame_s": 0.16}, {"stack": 1}, {"stack": 2.0}, {"candidate": "other"},
                     {"coefficients": [0]},
                     {"coefficients": [float("nan"), 0, 0, 0]},
                     {"coefficients": [float("inf"), 0, 0, 0]},
                     {"coefficients": ["0", 0, 0, 0]}]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "policy.json"
            for mutation in mutations:
                with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                    path.write_text(json.dumps(base | mutation))
                    load_policy(path)
            for malformed in ["{", "[]", "{}"]:
                with self.subTest(malformed=malformed), self.assertRaises(ValueError):
                    path.write_text(malformed)
                    load_policy(path)

    def test_invalid_ctc_offsets_are_rejected(self):
        for entry in [{}, {"start_offset": 0, "end_offset": float("nan")},
                      {"start_offset": float("inf"), "end_offset": 2},
                      {"start_offset": 0, "end_offset": -1}]:
            with self.subTest(entry=entry), self.assertRaises(ValueError):
                corrected_end_s(entry, 0, False, BoundaryPolicy())

    def test_prediction_needs_no_gold_text_or_future_fields(self):
        class OffsetsOnly(dict):
            def __getitem__(self, key):
                if key not in ("start_offset", "end_offset"):
                    raise AssertionError(f"unexpected runtime feature: {key}")
                return super().__getitem__(key)

        entry = OffsetsOnly(start_offset=5, end_offset=9)
        policy = BoundaryPolicy(coefficients=(-0.1, 0.1, 0, 0), candidate="linear")
        self.assertAlmostEqual(corrected_end_s(entry, 2, False, policy), 0.74)


if __name__ == "__main__":
    unittest.main()
