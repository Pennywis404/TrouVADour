"""Controlled offline diagnostic: identical saved features with gold vs live boundaries.

This is not a streaming demo. Gold TTS endpoints are used only as a diagnostic
control, never as input to the live client. No audio is captured or generated.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", required=True)
    parser.add_argument("--client-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    import numpy as np
    from c5_data import build, FRAMES
    from live_server_audio import AudioStream, BASE_MODEL, ROOT

    splits = json.loads((ROOT / "data/audio/splits.json").read_text())
    entry = splits[args.key]
    data = build(args.key, entry)
    rows = [json.loads(line) for line in args.client_trace.read_text().splitlines() if line.strip()]
    requests = [row for row in rows if row.get("event") == "model.request"]
    gold = [(word, v0 * 2, v1 * 2) for word, _, v0, v1, _ in data["segments"]]
    live = [(row["word"], row["frame_start"], row["frame_end"]) for row in requests]
    if [word for word, _, _ in gold] != [word for word, _, _ in live]:
        raise ValueError("This controlled comparison requires identical word sequences; use an aligned diagnostic case")
    frames_path = FRAMES / f"{args.key}.npy"
    frames = np.load(frames_path)
    stream = AudioStream(str(ROOT / "adapters/audio-build"))
    report = {
        "mode": "offline_cached_features_diagnostic_not_streaming", "key": args.key,
        "model": BASE_MODEL, "split": entry["split"], "client_trace": str(args.client_trace),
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
