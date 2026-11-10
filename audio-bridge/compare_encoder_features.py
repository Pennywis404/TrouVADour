"""Compare cached and captured online encoder arrays on CPU without altering them.

Usage:
  .venv/bin/python audio-bridge/compare_encoder_features.py \
      --cached data/audio/eleven_v3_frames/KEY.npy \
      --online data/runs/live/online-frames.npy --out data/runs/live/parity.json

A positive shift compares cached[i] with online[i + shift]: the matching online
row occurs later. Shift results are diagnostic only; no alignment is applied.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


EDGE_ROWS = 7
SHIFTS = tuple(range(-8, 9))
THRESHOLDS = {"row_cosine_mean_min": 0.99999, "row_cosine_p01_min": 0.9999,
              "relative_rmse_max": 0.001}


def validate_features(array, name):
    """Require a nonempty, finite floating-point (time, 512) array."""
    if (not isinstance(array, np.ndarray) or array.ndim != 2 or array.shape[1] != 512
            or array.shape[0] < 1 or not np.issubdtype(array.dtype, np.floating)):
        raise ValueError(f"{name} must be a nonempty floating-point array with shape (T, 512)")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    converted = array.astype(np.float64, copy=False)
    if not np.isfinite(converted).all():
        raise ValueError(f"{name} cannot be represented as finite float64 values")
    return converted


def metrics(cached, online):
    """Summarize aligned row pairs; empty regions have null numeric metrics."""
    count = len(cached)
    empty = {"rows": count, "row_cosine_mean": None, "row_cosine_p01": None,
             "row_cosine_min": None, "relative_rmse": None,
             "absolute_difference_max": None, "absolute_difference_p99": None,
             "cached_zero_rows": 0, "online_zero_rows": 0}
    if not count:
        return empty
    # Scaling before norms avoids overflow/underflow for finite input values.
    cached_scale = np.max(np.abs(cached), axis=1)
    online_scale = np.max(np.abs(online), axis=1)
    cached_scaled = cached / np.where(cached_scale == 0, 1, cached_scale)[:, None]
    online_scaled = online / np.where(online_scale == 0, 1, online_scale)[:, None]
    norm_product = np.linalg.norm(cached_scaled, axis=1) * np.linalg.norm(online_scaled, axis=1)
    cosine = np.divide(np.sum(cached_scaled * online_scaled, axis=1), norm_product,
                       out=np.zeros(count, dtype=np.float64), where=norm_product != 0)
    cosine[(cached_scale == 0) & (online_scale == 0)] = 1.0
    cosine = np.clip(cosine, -1.0, 1.0)
    scale = max(float(np.max(cached_scale)), float(np.max(online_scale)))
    if scale == 0:
        relative_rmse, absolute_max, absolute_p99 = 0.0, 0.0, 0.0
    else:
        scaled_difference = online / scale - cached / scale
        reference_norm = np.linalg.norm(cached / scale)
        relative_rmse = float(np.linalg.norm(scaled_difference) / reference_norm) if reference_norm else None
        absolute_max = float(np.max(np.abs(scaled_difference)) * scale)
        absolute_p99 = float(np.quantile(np.abs(scaled_difference), 0.99) * scale)
        # Null denotes an unrepresentable result rather than emitting invalid JSON.
        relative_rmse = relative_rmse if relative_rmse is None or np.isfinite(relative_rmse) else None
        absolute_max = absolute_max if np.isfinite(absolute_max) else None
        absolute_p99 = absolute_p99 if np.isfinite(absolute_p99) else None
    return {"rows": count, "row_cosine_mean": float(np.mean(cosine)),
            "row_cosine_p01": float(np.quantile(cosine, 0.01)), "row_cosine_min": float(np.min(cosine)),
            "relative_rmse": relative_rmse, "absolute_difference_max": absolute_max,
            "absolute_difference_p99": absolute_p99,
            "cached_zero_rows": int(np.sum(cached_scale == 0)),
            "online_zero_rows": int(np.sum(online_scale == 0))}


def compare_features(cached, online):
    """Return zero-shift, common-middle shift, and chunk-phase comparisons."""
    cached = validate_features(cached, "cached")
    online = validate_features(online, "online")
    count = min(len(cached), len(online))
    a, b = cached[:count], online[:count]
    middle_stop = max(EDGE_ROWS, count - EDGE_ROWS)
    middle_a, middle_b = a[EDGE_ROWS:middle_stop], b[EDGE_ROWS:middle_stop]
    zero = {"full": metrics(a, b), "first_7": metrics(a[:EDGE_ROWS], b[:EDGE_ROWS]),
            "middle": metrics(middle_a, middle_b),
            "last_7": metrics(a[max(0, count - EDGE_ROWS):], b[max(0, count - EDGE_ROWS):])}
    # Every shift uses the same cached rows, with both sides at least seven
    # rows from their file edges. This prevents changing the sample per shift.
    scan_start = max(EDGE_ROWS, EDGE_ROWS - min(SHIFTS))
    scan_stop = max(scan_start, min(len(cached) - EDGE_ROWS, len(online) - EDGE_ROWS - max(SHIFTS)))
    comparisons = []
    for shift in SHIFTS:
        comparison = metrics(cached[scan_start:scan_stop], online[scan_start + shift:scan_stop + shift])
        comparisons.append({"shift_frames": shift, "shift_seconds": shift * 0.08, "middle": comparison})
    usable = [row for row in comparisons if row["middle"]["rows"] and row["middle"]["relative_rmse"] is not None]
    best = min(usable, key=lambda row: (row["middle"]["relative_rmse"],
                                       -row["middle"]["row_cosine_mean"], abs(row["shift_frames"]),
                                       row["shift_frames"])) if usable else None
    phase_indices = np.arange(EDGE_ROWS, middle_stop)
    phases = [{"phase": phase, "middle": metrics(middle_a[phase_indices % 7 == phase],
                                                 middle_b[phase_indices % 7 == phase])}
              for phase in range(7)]
    middle = zero["middle"]
    has_metrics = bool(middle["rows"] and middle["relative_rmse"] is not None)
    metric_pass = (middle["row_cosine_mean"] >= THRESHOLDS["row_cosine_mean_min"]
                   and middle["row_cosine_p01"] >= THRESHOLDS["row_cosine_p01_min"]
                   and middle["relative_rmse"] <= THRESHOLDS["relative_rmse_max"]) if has_metrics else None
    best_shift = best["shift_frames"] if best else None
    shape_match = cached.shape == online.shape
    passed = bool(metric_pass and shape_match and best_shift == 0) if metric_pass is not None and best else None
    return {"schema_version": 1, "mode": "cpu_only_encoder_feature_comparison",
            "n_frames": {"cached": len(cached), "online": len(online), "zero_shift_overlap": count,
                         "cached_unmatched_tail": len(cached) - count, "online_unmatched_tail": len(online) - count},
            "zero_shift": zero,
            "shift_scan": {"definition": "cached[i] compared with online[i + shift_frames]; positive means matching online row occurs later",
                           "common_cached_index_range": [scan_start, scan_stop],
                           "region": "same cached rows at every shift; both arrays exclude first and last seven rows",
                           "ranking": "lowest relative RMSE, then highest mean cosine; ties prefer smaller absolute shift",
                           "comparisons": comparisons, "best_shift_frames": best_shift,
                           "best_shift_seconds": best_shift * 0.08 if best_shift is not None else None},
            "modulo_7_phase": {"definition": "zero-shift middle rows grouped by absolute cached row index modulo 7", "phases": phases},
            "heuristic_screen": {"thresholds": THRESHOLDS, "region": "zero_shift.middle",
                                 "metric_thresholds_pass": metric_pass, "shape_matches": shape_match,
                                 "zero_shift_is_best": best_shift == 0 if best else None, "passed": passed,
                                 "interpretation": "Engineering near-identity screen only; no guarantee of identical decoder outputs or semantic behavior. No alignment mutation is performed."},
            "metric_definitions": {"relative_rmse": "norm(online - cached) / norm(cached), equivalent to RMSE ratio",
                                   "zero_rows": "cosine assigned 1 when both rows are zero, 0 when only one is zero; relative RMSE null if reference norm is zero and arrays differ",
                                   "empty_regions": "rows=0 and numeric metrics=null; first/last regions can overlap in short arrays"}}


def _input_metadata(path, array):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path.resolve()), "shape": list(array.shape), "dtype": str(array.dtype), "sha256": digest.hexdigest()}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cached", type=Path, required=True)
    parser.add_argument("--online", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.resolve() in (args.cached.resolve(), args.online.resolve()):
        parser.error("--out must be separate from the input feature files")
    cached = np.load(args.cached, allow_pickle=False)
    online = np.load(args.online, allow_pickle=False)
    report = compare_features(cached, online)
    report["inputs"] = {"cached": _input_metadata(args.cached, cached), "online": _input_metadata(args.online, online)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"out": str(args.out.resolve()), "n_frames": report["n_frames"],
                      "zero_shift_middle": report["zero_shift"]["middle"],
                      "best_shift_frames": report["shift_scan"]["best_shift_frames"],
                      "heuristic_screen": report["heuristic_screen"]}, allow_nan=False))


if __name__ == "__main__":
    main()
