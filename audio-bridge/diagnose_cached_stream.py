"""Controlled offline diagnostic: identical saved features with gold vs live boundaries.

This is not a streaming demo. Gold TTS endpoints are used only as a diagnostic
control, never as input to the live client. No audio is captured or generated.
--frames-npy can supply saved online features for the same offline control;
--adapter selects a checkpoint. Neither option turns this into a live replay.
"""
import argparse
import hashlib
import json
from numbers import Integral
from pathlib import Path
import time


def validate_features_and_segments(frames, partitions):
    """Reject invalid saved features or acoustic cuts before loading a decoder."""
    import numpy as np

    if (frames.ndim != 2 or frames.shape[1] != 512 or frames.shape[0] < 1
            or not np.issubdtype(frames.dtype, np.number) or np.iscomplexobj(frames)
            or not np.isfinite(frames).all()):
        raise ValueError("Expected finite real numeric saved features with shape (T, 512), T > 0")
    available = len(frames) // 2 * 2
    for label, segments in partitions.items():
        cursor = 0
        for index, (_, first, end) in enumerate(segments):
            if any(isinstance(value, bool) or not isinstance(value, Integral) for value in (first, end)):
                raise ValueError(f"{label}/{index}: frame offsets must be integers")
            if first % 2 or end % 2 or first != cursor or not 0 <= first <= end <= available:
                raise ValueError(f"{label}/{index}: cuts must be even, contiguous and within {available} available paired frames")
            cursor = end


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", required=True)
    parser.add_argument("--client-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames-npy", type=Path, help="override cached features with a saved (T,512) array; offline control only")
    parser.add_argument("--adapter", type=Path, help="adapter/projector directory; defaults to the original audio-build checkpoint")
    args = parser.parse_args()

    import numpy as np
    from c5_data import build, FRAMES, ROOT

    splits = json.loads((ROOT / "data/audio/splits.json").read_text())
    entry = splits[args.key]
    data = build(args.key, entry)
    rows = [json.loads(line) for line in args.client_trace.read_text().splitlines() if line.strip()]
    requests = [row for row in rows if row.get("event") == "model.request"]
    gold = [(word, v0 * 2, v1 * 2) for word, _, v0, v1, _ in data["segments"]]
    live = [(row["word"], row["frame_start"], row["frame_end"]) for row in requests]
    if [word for word, _, _ in gold] != [word for word, _, _ in live]:
        raise ValueError("This controlled comparison requires identical word sequences; use an aligned diagnostic case")
    frames_path = (args.frames_npy or FRAMES / f"{args.key}.npy").resolve()
    frames = np.load(frames_path, allow_pickle=False)
    validate_features_and_segments(frames, {"gold": gold, "live_ctc": live})
    adapter = (args.adapter or ROOT / "adapters/audio-build").resolve()
    from live_server_audio import AudioStream, BASE_MODEL
    stream = AudioStream(str(adapter))
    report = {
        "mode": "offline_saved_features_diagnostic_not_streaming", "is_streaming": False, "key": args.key,
        "model": BASE_MODEL, "split": entry["split"], "client_trace": str(args.client_trace),
        "adapter_path": str(adapter), "frames_path": str(frames_path),
        "feature_source": "explicit_saved_features_override" if args.frames_npy else "original_cached_features",
        "frames_dtype": str(frames.dtype), "frames_shape": list(frames.shape),
        "frames_sha256": hashlib.sha256(frames_path.read_bytes()).hexdigest(),
        "gold": [answer for _, _, _, _, answer in data["segments"]], "conditions": [],
    }
    scene_before = [line for line in entry["example"]["scene_before"] if isinstance(line, str)]
    for label, use_cache, segments in [("gold_boundaries_cache", True, gold),
                                       ("gold_boundaries_no_cache", False, gold),
                                       ("live_ctc_boundaries_cache", True, live)]:
        stream.use_cache = use_cache
        stream.reset(scene_before)
        started = time.perf_counter()
        output = []
        print(f"\n{label}", flush=True)
        for word, first, end in segments:
            edits = stream.feed(frames[first:end], word)
            output.append({"word": word, "frame_start": first, "frame_end": end, "edits": edits})
            if edits:
                print(f"{word}: {' ; '.join(edits)}", flush=True)
        result = {"condition": label, "use_cache": use_cache, "seconds": time.perf_counter() - started,
                  "word_outputs": output, "edits": [edit for row in output for edit in row["edits"]]}
        report["conditions"].append(result)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved {args.out}", flush=True)


if __name__ == "__main__":
    main()
