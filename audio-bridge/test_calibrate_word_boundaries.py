"""Calibration independence and checkpoint-selection checks; no model imports."""
import json
from pathlib import Path
import tempfile
import unittest

from boundary_calibration import BoundaryPolicy, feature_vector
from calibrate_word_boundaries import (
    add_selected_boundaries, candidate_metrics, choose_policy, collect_pairs,
    fit_candidates, read_allowed_index, select_examples,
)


def example(split, *, end=0.4, gold_end=0.72, gold_frame_end=10, n_frames=20):
    entry = {"start_offset": 1, "end_offset": round(end / 0.08) - 1}
    return {"key": split, "split": split, "n_frames": n_frames, "words": [
        {"gold_end_s": gold_end, "gold_frame_end": gold_frame_end,
         "ctc_start_offset": entry["start_offset"], "ctc_end_offset": entry["end_offset"],
         "ctc_end_s": end, "features": list(feature_vector(entry, 0, True))}]}


class SelectionTests(unittest.TestCase):
    def test_test_entries_are_filtered_before_their_words_are_accessed(self):
        splits = {"test": {"split": "test"}, "train": {"split": "train", "words": ["a"]},
                  "valid": {"split": "valid", "words": ["b"]}}
        index = {"train": {"ctc": "a"}, "valid": {"ctc": "b"}}
        selected, coverage = select_examples(splits, index, 100)
        self.assertEqual(set(selected), {"train", "valid"})
        self.assertEqual(coverage["train"]["index_text_exact"], 1)

    def test_index_filters_key_before_parsing_nonselected_ctc_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "index.jsonl"
            path.write_text('{"key": "test", "ctc": INVALID_JSON}\n' +
                            json.dumps({"key": "train", "ctc": "a"}) + "\n")
            self.assertEqual(read_allowed_index(path, {"train"}), {"train": {"key": "train", "ctc": "a"}})

    def test_hash_selection_is_order_independent_and_keeps_all_matching_valid(self):
        splits = {str(i): {"split": "train", "words": ["a"]} for i in range(10)}
        splits.update({"v1": {"split": "valid", "words": ["a"]},
                       "v2": {"split": "valid", "words": ["a"]},
                       "bad": {"split": "valid", "words": ["wrong"]}})
        index = {key: {"ctc": "a"} for key in splits}
        first, coverage = select_examples(splits, index, 3)
        second, _ = select_examples(dict(reversed(list(splits.items()))), index, 3)
        self.assertEqual(list(first), list(second))
        self.assertEqual(sum(row["split"] == "train" for row in first.values()), 3)
        self.assertEqual(coverage["valid"]["selected"], 2)
        self.assertEqual(coverage["valid"]["index_text_mismatch"], 1)

    def test_collection_rejects_test_before_opening_features_or_gold(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Only TRAIN/VALID"):
                collect_pairs({"test": {"split": "test"}}, lambda _: self.fail("decoder called"),
                              frames_dir=directory, gold_builder=lambda *_: self.fail("gold called"))


class FittingTests(unittest.TestCase):
    def test_valid_targets_do_not_affect_fitted_coefficients(self):
        train = example("train")
        first = fit_candidates([train, example("valid", gold_end=0.1)], 1e-3)
        second = fit_candidates([train, example("valid", gold_end=9.0)], 1e-3)
        self.assertEqual([policy.coefficients for policy in first], [policy.coefficients for policy in second])
        self.assertAlmostEqual(first[1].coefficients[0], 0.32)

    def test_policy_is_selected_only_by_valid_grid_error(self):
        pairs = [example("train", gold_end=0.4, gold_frame_end=6), example("valid")]
        candidates = [BoundaryPolicy(), BoundaryPolicy(coefficients=(0.32, 0, 0, 0), candidate="constant")]
        selected, metrics = choose_policy(pairs, candidates)
        self.assertEqual(selected.candidate, "constant")
        self.assertGreater(metrics["constant"]["train"]["grid_endpoint_mae_s"], metrics["raw"]["train"]["grid_endpoint_mae_s"])
        self.assertEqual(metrics["constant"]["valid"]["grid_endpoint_mae_s"], 0)

    def test_raw_is_retained_on_tie_and_on_degradation(self):
        pairs = [example("train", gold_end=0.4, gold_frame_end=6), example("valid", gold_end=0.4, gold_frame_end=6)]
        for shift in (0.0, 0.32):
            with self.subTest(shift=shift):
                selected, _ = choose_policy(pairs, [BoundaryPolicy(), BoundaryPolicy(coefficients=(shift, 0, 0, 0), candidate="constant")])
                self.assertEqual(selected.candidate, "raw")

    def test_scoring_uses_actual_training_boundary_and_runtime_pair_clamp(self):
        # Gold boundary intentionally differs from ceil(gold timestamp/.16).
        pair = example("valid", end=0.4, gold_end=0.32, gold_frame_end=6, n_frames=5)
        metrics = candidate_metrics([pair], BoundaryPolicy(), "valid")
        self.assertAlmostEqual(metrics["grid_endpoint_mae_s"], 0.16)
        add_selected_boundaries([pair], BoundaryPolicy())
        self.assertEqual(pair["words"][0]["selected_frame_end"], 4)


if __name__ == "__main__":
    unittest.main()
