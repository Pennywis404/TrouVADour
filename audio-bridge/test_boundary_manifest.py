"""Offline boundary adaptation checks; no MLX, NeMo, models or accelerators."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import c5_data
from c5_build import better_checkpoint, edit_counts, parse_args


def split_entry(split="train"):
    return {"split": split, "words": ["make", "cube"], "example": {
        "scene_before": ["+ old: sphere r=1"], "utterance": "make cube ‹1›",
        "edits": {"1": "+ cube: box"}, "commit": []}}


def boundary_entry(split="train", key="audio"):
    return {"key": key, "split": split, "n_frames": 15, "scene_before": ["INJECTED SCENE"], "words": [
        {"index": 0, "word": "make", "selected_frame_start": 0, "selected_frame_end": 4, "answer": "INJECTED ANSWER"},
        {"index": 1, "word": "cube", "selected_frame_start": 4, "selected_frame_end": 10, "answer": "INJECTED ANSWER"}]}


class ManifestValidationTests(unittest.TestCase):
    def test_accepts_empty_segments_and_odd_unused_tail(self):
        entry = boundary_entry()
        entry["words"][1].update(selected_frame_start=4, selected_frame_end=4)
        self.assertIs(c5_data.validate_boundary_entry("audio", split_entry(), entry, 15), entry)

    def test_rejects_split_leakage_before_feature_read(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "manifest.json"
            path.write_text(json.dumps({"schema_version": 1, "frame_s": 0.08, "stack": 2,
                                        "examples": [boundary_entry("test")]}))
            with patch.object(c5_data.np, "load", side_effect=AssertionError("feature file was accessed")):
                with self.assertRaisesRegex(ValueError, "TEST/unused"):
                    c5_data.load_boundary_manifest(path, {"audio": {"split": "test"}})

    def test_rejects_unknown_key_duplicate_and_word_mismatch(self):
        entry = boundary_entry()
        entry["words"][0]["word"] = "different"
        with self.assertRaisesRegex(ValueError, "exactly match"):
            c5_data.validate_boundary_entry("audio", split_entry(), entry, 15)
        entry = boundary_entry("valid")
        with self.assertRaisesRegex(ValueError, "key/split"):
            c5_data.validate_boundary_entry("audio", split_entry(), entry, 15)

    def test_rejects_noninteger_odd_backward_gapped_and_unavailable_boundaries(self):
        changes = [(0, "selected_frame_end", True), (0, "selected_frame_end", 4.0),
                   (0, "selected_frame_end", 3), (0, "selected_frame_start", 2),
                   (1, "selected_frame_start", 6), (1, "selected_frame_end", 2),
                   (1, "selected_frame_end", 16)]
        for index, field, value in changes:
            with self.subTest(field=field, value=value):
                entry = boundary_entry()
                entry["words"][index][field] = value
                with self.assertRaises(ValueError):
                    c5_data.validate_boundary_entry("audio", split_entry(), entry, 15)

    def test_build_replaces_only_partitions_and_manifest_restricts_keys(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            audio, frames = root / "audio", root / "frames"
            audio.mkdir()
            frames.mkdir()
            (root / "data/audio").mkdir(parents=True)
            source = split_entry()
            (root / "data/audio/splits.json").write_text(json.dumps({"audio": source, "ignored": split_entry()}))
            text = "make cube"
            (audio / "audio.json").write_text(json.dumps({"text": text, "alignment": {
                "characters": list(text), "character_end_times_seconds": [(index + 1) / 10 for index in range(len(text))]}}))
            np.save(frames / "audio.npy", np.zeros((15, 512), dtype=np.float16))
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"schema_version": 1, "frame_s": 0.08, "stack": 2,
                                            "examples": [boundary_entry()]}))
            with patch.object(c5_data, "ROOT", root), patch.object(c5_data, "AUDIO", audio), patch.object(c5_data, "FRAMES", frames):
                old = c5_data.build("audio", source)
                rows = c5_data.load_split("train", manifest)
            self.assertEqual([key for key, _ in rows], ["audio"])
            changed = rows[0][1]
            self.assertEqual(changed["scene"], old["scene"])
            self.assertEqual([(s[0], s[1], s[4]) for s in changed["segments"]], [(s[0], s[1], s[4]) for s in old["segments"]])
            self.assertEqual([(s[2], s[3]) for s in changed["segments"]], [(0, 2), (2, 5)])
            self.assertNotIn("INJECTED", str(changed))


class TrainerSelectionTests(unittest.TestCase):
    def test_import_does_not_import_accelerator_libraries(self):
        folder = str(Path(__file__).resolve().parent)
        code = "import sys; sys.path.insert(0, " + repr(folder) + "); import c5_build; assert 'mlx.core' not in sys.modules; assert 'mlx_lm' not in sys.modules"
        subprocess.run([sys.executable, "-c", code], check=True, capture_output=True)

    def test_counts_edits_with_precision_penalty_and_word_timing(self):
        self.assertEqual(edit_counts(["<wait>", "+ a ; commit a"], ["+ extra", "+ a"]), (1, 2, 2))
        self.assertEqual(edit_counts(["+ a", "<wait>"], ["<wait>", "+ a"]), (0, 1, 1))
        self.assertEqual(edit_counts(["+ a ; + a"], ["+ a"]), (1, 2, 1))

    def test_f1_wins_over_loss_and_baseline_wins_when_neither_improves(self):
        baseline = {"edit_f1": 0.5, "val_loss": 0.2}
        self.assertTrue(better_checkpoint({"edit_f1": 0.6, "val_loss": 0.3}, baseline))
        self.assertTrue(better_checkpoint({"edit_f1": 0.5, "val_loss": 0.1}, baseline))
        self.assertFalse(better_checkpoint({"edit_f1": 0.4, "val_loss": 0.1}, baseline))
        self.assertFalse(better_checkpoint(baseline, baseline))

    def test_resume_defaults_to_existing_projector_and_refuses_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            resume = root / "resume"
            resume.mkdir()
            (resume / "adapter_config.json").write_text(json.dumps({"fine_tune_type": "lora", "num_layers": 16,
                "lora_parameters": {"rank": 8, "scale": 20.0, "dropout": 0.0},
                "model": "mlx-community/Qwen3-4B-Instruct-2507-4bit"}))
            args = parse_args(["--resume-adapter", str(resume), "--out", str(root / "new")])
            self.assertEqual(Path(args.projector).resolve(), (resume / "projector.safetensors").resolve())
            args = parse_args(["--resume-adapter", str(resume), "--projector", "explicit.safetensors", "--out", str(root / "new")])
            self.assertEqual(args.projector, "explicit.safetensors")
            with patch("sys.stderr"):
                with self.assertRaises(SystemExit):
                    parse_args(["--resume-adapter", str(resume), "--out", str(resume)])
                occupied = root / "occupied"
                occupied.mkdir()
                (occupied / "keep").write_text("original")
                with self.assertRaises(SystemExit):
                    parse_args(["--out", str(occupied)])
            self.assertEqual((occupied / "keep").read_text(), "original")


if __name__ == "__main__":
    unittest.main()
