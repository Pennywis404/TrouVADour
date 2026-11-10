"""Fit a runtime CTC boundary correction using TRAIN and VALID cached features.

This offline calibration reads gold timestamps only for TRAIN/VALID supervision.
It never evaluates the decoder, changes model weights, runs the ASR encoder, or
reads TEST utterances/timestamps/CTC text. Only the frozen CTC head is evaluated.

  encoder-test/.venv/bin/python audio-bridge/calibrate_word_boundaries.py \
      --out-dir data/runs/boundary-calibration-20261110

The resulting policy.json contains four global coefficients. The paired gold
timestamps remain in a separate offline manifest, never in the runtime policy.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np

from boundary_calibration import BoundaryPolicy, corrected_end_s, feature_vector, projector_frame_end
from c5_data import FRAMES, ROOT, build as build_training_example, heard_words

MODEL = "nvidia/stt_en_fastconformer_hybrid_large_streaming_multi"
FRAME_S = 0.08
STACK = 2
GRID_S = FRAME_S * STACK
KEY_FIELD = re.compile(r'"key"\s*:\s*"([^"\\]+)"')


def normalized_words(text):
    return [word for raw in text.split() for word in heard_words(raw)]


def read_allowed_index(path, allowed_keys):
    """Filter the key before parsing a row, so TEST CTC text is never inspected."""
    out = {}
    with Path(path).open() as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            match = KEY_FIELD.search(line)
            if match is None:
                raise ValueError(f"Index row {line_number} has no plain key field")
            if match[1] not in allowed_keys:
                continue
            row = json.loads(line)
            if row["key"] in out:
                raise ValueError(f"Duplicate allowed key in frame index: {row['key']}")
            out[row["key"]] = row
    return out


def select_examples(splits, index, train_limit):
    """Deterministic coverage selection; no timestamp or model-quality filtering."""
    allowed = {key: entry for key, entry in splits.items() if entry["split"] in ("train", "valid")}
    candidates = {"train": [], "valid": []}
    coverage = {split: {"available": 0, "missing_index": 0, "index_text_mismatch": 0,
                        "index_text_exact": 0, "selected": 0} for split in candidates}
    for key, entry in allowed.items():
        split = entry["split"]
        coverage[split]["available"] += 1
        if key not in index:
            coverage[split]["missing_index"] += 1
        elif normalized_words(index[key]["ctc"]) != entry["words"]:
            coverage[split]["index_text_mismatch"] += 1
        else:
            candidates[split].append(key)
            coverage[split]["index_text_exact"] += 1
    order = lambda key: (hashlib.sha256(key.encode()).hexdigest(), key)
    selected = {}
    for split in ("train", "valid"):
        keys = sorted(candidates[split], key=order)
        if split == "train":
            keys = keys[:train_limit]
        coverage[split]["selected"] = len(keys)
        for key in keys:
            selected[key] = allowed[key]
    return selected, coverage


def make_head_decoder(device):
    """Load the checkpoint, but call its CTC head only, never its encoder."""
    import torch
    import nemo.collections.asr as nemo_asr
    from omegaconf import OmegaConf

    model = nemo_asr.models.ASRModel.from_pretrained(MODEL, map_location=device)
    model.eval()
    decoding = copy.deepcopy(model.cfg.aux_ctc.decoding)
    OmegaConf.set_struct(decoding, False)
    decoding.compute_timestamps = True
    decoding.ctc_timestamp_type = "word"
    model.change_decoding_strategy(decoding, decoder_type="ctc")

    def decode(frames):
        with torch.inference_mode():
            # Saved features are (time, channels) float16. This is the same
            # CTC head input shape/dtype used by live_mic.ctc_words().
            enc = torch.from_numpy(np.asarray(frames, dtype=np.float32).T.copy())[None].to(device)
            hypothesis = model.ctc_decoding.ctc_decoder_predictions_tensor(
                decoder_outputs=model.ctc_decoder(encoder_output=enc),
                decoder_lengths=torch.tensor([enc.size(-1)], device=device),
                return_hypotheses=True)[0]
            timestamps = getattr(hypothesis, "timestamp", None)
            if not isinstance(timestamps, dict) or "word" not in timestamps:
                raise RuntimeError("NeMo returned no CTC word offsets")
            return [{"word": str(word["word"]), "start_offset": int(word["start_offset"]),
                     "end_offset": int(word["end_offset"])} for word in timestamps["word"]]

    return decode


def collect_pairs(selected, decode, *, frames_dir=FRAMES, gold_builder=build_training_example):
    paired, skipped = [], []
    for number, (key, entry) in enumerate(selected.items(), 1):
        # selected is already strictly TRAIN/VALID. Keep the guard here before
        # opening either features or alignment, including for programmatic use.
        if entry["split"] not in ("train", "valid"):
            raise ValueError("Only TRAIN/VALID entries may reach calibration")
        frame_path = Path(frames_dir) / f"{key}.npy"
        try:
            frames = np.load(frame_path, allow_pickle=False)
            if frames.ndim != 2 or frames.shape[1] != 512 or not np.isfinite(frames).all():
                raise ValueError("Expected finite cached features with shape (T, 512)")
            ctc = decode(frames)
            hypothesis_words = [word["word"] for word in ctc]
            if hypothesis_words != entry["words"]:
                skipped.append({"key": key, "split": entry["split"], "reason": "redecoded_ctc_text_mismatch",
                                "expected_words": entry["words"], "ctc_words": hypothesis_words})
                continue
            # Reuse the actual training builder, including its original float
            # ceil behavior, rather than reconstructing idealized gold slices.
            training = gold_builder(key, entry)
            if [segment[0] for segment in training["segments"]] != entry["words"]:
                raise ValueError("TRAIN/VALID gold words disagree with saved split words")
            n_frames = int(frames.shape[0])
            words = []
            for index, ((word, end, gold_start, gold_end, answer), ctc_word) in enumerate(zip(training["segments"], ctc)):
                features = feature_vector(ctc_word, index, index == len(ctc) - 1)
                words.append({"index": index, "word": word, "gold_end_s": float(end),
                              "gold_frame_start": gold_start * STACK, "gold_frame_end": gold_end * STACK,
                              "ctc_start_offset": ctc_word["start_offset"],
                              "ctc_end_offset": ctc_word["end_offset"],
                              "ctc_end_s": (ctc_word["end_offset"] + 1) * FRAME_S,
                              "features": list(features), "answer": answer})
            if not words:
                raise ValueError("No words in calibration example")
            paired.append({"key": key, "split": entry["split"], "n_frames": n_frames,
                           "frames_path": str(frame_path.resolve()),
                           "frames_sha256": hashlib.sha256(frame_path.read_bytes()).hexdigest(),
                           "scene_before": [line for line in entry["example"]["scene_before"] if isinstance(line, str)],
                           "words": words})
        except (OSError, ValueError, KeyError, AssertionError) as error:
            skipped.append({"key": key, "split": entry["split"], "reason": "invalid_training_pair",
                            "error": f"{type(error).__name__}: {error}"})
        finally:
            if number % 10 == 0 or number == len(selected):
                print(f"CTC-head calibration {number}/{len(selected)}: {len(paired)} paired, {len(skipped)} skipped", flush=True)
    return paired, skipped


def fit_candidates(paired, ridge):
    # VALID pairs are deliberately excluded from every fitted coefficient.
    train_words = [word for example in paired if example["split"] == "train" for word in example["words"]]
    if not train_words:
        raise ValueError("No matched TRAIN word pairs for fitting")
    features = np.asarray([word["features"] for word in train_words], dtype=np.float64)
    residual = np.asarray([word["gold_end_s"] - word["ctc_end_s"] for word in train_words], dtype=np.float64)
    penalty = np.diag([0.0, ridge, ridge, ridge])
    coefficients = np.linalg.lstsq(features.T @ features + penalty, features.T @ residual, rcond=None)[0]
    return [BoundaryPolicy(coefficients=(0.0, 0.0, 0.0, 0.0), candidate="raw"),
            BoundaryPolicy(coefficients=(float(np.median(residual)), 0.0, 0.0, 0.0), candidate="constant"),
            BoundaryPolicy(coefficients=tuple(float(value) for value in coefficients), candidate="linear")]


def candidate_metrics(paired, policy, split):
    absolute, grid_absolute = [], []
    for example in paired:
        if example["split"] != split:
            continue
        cursor = 0
        for index, word in enumerate(example["words"]):
            entry = {"start_offset": word["ctc_start_offset"], "end_offset": word["ctc_end_offset"]}
            predicted = corrected_end_s(entry, index, index == len(example["words"]) - 1, policy)
            boundary = min(max(cursor, projector_frame_end(predicted)), example["n_frames"] // STACK * STACK)
            absolute.append(abs(predicted - word["gold_end_s"]))
            grid_absolute.append(abs(boundary - word["gold_frame_end"]) * FRAME_S)
            cursor = boundary
    if not absolute:
        raise ValueError(f"No matched {split.upper()} word pairs for policy evaluation")
    return {"examples": sum(example["split"] == split for example in paired), "words": len(absolute),
            "endpoint_mae_s": float(np.mean(absolute)), "grid_endpoint_mae_s": float(np.mean(grid_absolute))}


def choose_policy(paired, candidates):
    metrics = {policy.candidate: {split: candidate_metrics(paired, policy, split) for split in ("train", "valid")}
               for policy in candidates}
    # Stable ties prefer the simpler candidate, and raw remains the fallback
    # unless held-out VALID grid MAE strictly improves.
    chosen = candidates[0]
    best = metrics[chosen.candidate]["valid"]["grid_endpoint_mae_s"]
    for policy in candidates[1:]:
        score = metrics[policy.candidate]["valid"]["grid_endpoint_mae_s"]
        if score < best - 1e-12:
            chosen, best = policy, score
    return chosen, metrics


def add_selected_boundaries(paired, policy):
    for example in paired:
        cursor = 0
        for index, word in enumerate(example["words"]):
            entry = {"start_offset": word["ctc_start_offset"], "end_offset": word["ctc_end_offset"]}
            end_s = corrected_end_s(entry, index, index == len(example["words"]) - 1, policy)
            boundary = min(max(cursor, projector_frame_end(end_s)), example["n_frames"] // STACK * STACK)
            word.update(selected_end_s=end_s, selected_frame_start=cursor, selected_frame_end=boundary)
            cursor = boundary


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True, help="new or empty artifact directory")
    parser.add_argument("--train-limit", type=int, default=100)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    if args.train_limit < 1 or not math.isfinite(args.ridge) or args.ridge <= 0:
        parser.error("--train-limit must be positive and --ridge must be finite and positive")
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        parser.error("--out-dir must be new or empty; existing artifacts are preserved")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    splits_path = ROOT / "data/audio/splits.json"
    # Filter before consulting example contents, metadata, or feature files.
    splits = {key: entry for key, entry in json.loads(splits_path.read_text()).items()
              if entry["split"] in ("train", "valid")}
    index = read_allowed_index(FRAMES / "index.jsonl", set(splits))
    selected, coverage = select_examples(splits, index, args.train_limit)
    if not any(entry["split"] == "train" for entry in selected.values()) or not any(entry["split"] == "valid" for entry in selected.values()):
        raise ValueError("Both TRAIN and VALID require an index-text-matched example")
    print(json.dumps({"coverage": coverage, "mode": "frozen_ctc_head_on_cached_features_only"}), flush=True)
    paired, skipped = collect_pairs(selected, make_head_decoder(args.device))
    candidates = fit_candidates(paired, args.ridge)
    chosen, metrics = choose_policy(paired, candidates)
    add_selected_boundaries(paired, chosen)
    for split in coverage:
        coverage[split]["paired"] = sum(example["split"] == split for example in paired)
        coverage[split]["skipped_after_selection"] = sum(row["split"] == split for row in skipped)
    provenance = {"mode": "offline_train_valid_ctc_head_calibration", "model": MODEL,
                  "created_at": datetime.now(timezone.utc).isoformat(), "device": args.device,
                  "train_limit": args.train_limit, "ridge": args.ridge, "uses_test": False,
                  "train_keys": [example["key"] for example in paired if example["split"] == "train"],
                  "valid_keys": [example["key"] for example in paired if example["split"] == "valid"],
                  "selection_order": "sha256(audio_key), ascending", "frame_source": str(FRAMES),
                  "limitation": "Full cached-feature CTC hypotheses; online-prefix timing and human speech remain separate checks."}
    policy = {"schema_version": 1, "frame_s": FRAME_S, "stack": STACK,
              "coefficients": list(chosen.coefficients), "candidate": chosen.candidate,
              "selection_metric": "valid_160ms_grid_endpoint_mae_s", "metrics": metrics,
              "coverage": coverage, "provenance": provenance}
    manifest = {"schema_version": 1, "frame_s": FRAME_S, "stack": STACK,
                "purpose": "offline_training_supervision_not_runtime_input", "selected_candidate": chosen.candidate,
                "examples": paired, "provenance": provenance}
    report = {"status": "complete", "selected_candidate": chosen.candidate,
              "coefficients": list(chosen.coefficients), "metrics": metrics, "coverage": coverage,
              "skipped": skipped, "selected_keys": {split: [key for key, entry in selected.items() if entry["split"] == split]
                                                      for split in ("train", "valid")},
              "artifacts": {name: str((args.out_dir / name).resolve()) for name in
                            ("policy.json", "paired_boundaries.json", "report.json")}, "provenance": provenance}
    write_json(args.out_dir / "paired_boundaries.json", manifest)
    write_json(args.out_dir / "report.json", report)
    write_json(args.out_dir / "policy.json", policy)
    print(f"Selected {chosen.candidate}: VALID grid MAE {metrics[chosen.candidate]['valid']['grid_endpoint_mae_s']:.6f}s "
          f"(raw {metrics['raw']['valid']['grid_endpoint_mae_s']:.6f}s) -> {args.out_dir / 'policy.json'}", flush=True)


if __name__ == "__main__":
    main()
