"""Causal supervision controls without models or accelerator imports."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import causal_tree_data as causal
from c5_build import better_causal_checkpoint


def source():
    return {"scene": "TRUSTED SCENE", "n_vectors": 10,
            "segments": [("a", .32, 0, 2, "<wait>"),
                         ("tree", .64, 2, 4, "+ tree1: tree h=4"),
                         ("left", 1.28, 4, 8, "tree1.at=left_of(house1) ; commit tree1")]}


class CausalTests(unittest.TestCase):
    def test_never_emits_an_action_before_its_required_acoustic_end(self):
        words = [{"word": "different", "selected_frame_start": 0, "selected_frame_end": 6},
                 {"word": "labels", "selected_frame_start": 6, "selected_frame_end": 12}]
        data = causal.retime(source(), words, 20)
        self.assertEqual([segment[4] for segment in data["segments"]],
                         ["<wait>", "+ tree1: tree h=4", "tree1.at=left_of(house1) ; commit tree1"])
        self.assertTrue(data["is_tree_case"])
        self.assertEqual(data["scene"], "TRUSTED SCENE")

    def test_aggregation_preserves_every_operation_and_order(self):
        data = causal.retime(source(), [{"word": "anything", "selected_frame_end": 20, "answer": "INJECTED"}], 20)
        self.assertEqual(data["segments"][0][4], "+ tree1: tree h=4 ; tree1.at=left_of(house1) ; commit tree1")
        self.assertNotIn("INJECTED", str(data))

    def test_final_tail_uses_available_audio_and_fails_instead_of_dropping_actions(self):
        words = [{"word": "last", "selected_frame_end": 8}]
        data = causal.retime(source(), words, 21)
        self.assertEqual(data["segments"][-1][0], "<final>")
        self.assertEqual(data["segments"][-1][3], 10)
        with self.assertRaisesRegex(ValueError, "no actions were discarded"):
            causal.retime(source(), words, 20, max_tail_frames=2)

    def test_test_split_rejected_before_features_or_trusted_source_are_read(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "data/audio").mkdir(parents=True)
            (root / "data/audio/splits.json").write_text(json.dumps({"bad": {"split": "test"}}))
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"schema_version": 1, "frame_s": .08, "stack": 2,
                                            "examples": [{"key": "bad", "split": "test"}]}))
            with patch.object(causal, "ROOT", root), patch.object(causal.np, "load", side_effect=AssertionError("features read")):
                with self.assertRaisesRegex(ValueError, "TEST is forbidden"):
                    causal.load_split("train", manifest)

    def test_tree_improvement_cannot_cross_general_dev_floor(self):
        base = {"tree_case_edit_f1": 0., "general_edit_f1": .1, "val_loss": .4}
        self.assertFalse(better_causal_checkpoint({"tree_case_edit_f1": 1., "general_edit_f1": .09, "val_loss": .2}, base, base))
        self.assertTrue(better_causal_checkpoint({"tree_case_edit_f1": .5, "general_edit_f1": .1, "val_loss": .5}, base, base))


if __name__ == "__main__":
    unittest.main()
