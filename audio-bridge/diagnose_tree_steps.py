"""Offline control of acoustic partitions and prior-response history.

This is NOT a live demo or an unseen benchmark. Each condition uses identical
saved acoustic features and checkpoint weights. Only prior response history is
teacher-forced, after recording the current prediction; no future audio or
transcript words enter the decoder. Gold partitions/history are offline controls.

  .venv/bin/python audio-bridge/diagnose_tree_steps.py \
      --client-trace data/runs/live/accept-20261110-ex31-a4-client.jsonl \
      --out data/runs/live/tree-steps-original.json --probe-logprobs

Importing the module does not import MLX or load models. Run model inference
explicitly and sequentially with other accelerator work.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time


ROOT = Path(__file__).resolve().parent.parent


def canonical_response(edits):
    return " ; ".join(edits) if edits else "<wait>"


def response_prefix(stream, predicted_line):
    """Remove only feed()'s canonical predicted answer from no-cache context."""
    if stream.use_cache:
        raise ValueError("History controls require use_cache=False")
    length = len(stream.tok.encode(" " + predicted_line + "\n"))
    if not 0 < length < len(stream.ctx):
        raise ValueError("Cannot identify the predicted response suffix")
    return stream.ctx[:-length]


def force_prior_response(stream, prompt, target, array_ops):
    """Install the current target for the NEXT prediction, never the current one."""
    answer = stream.embed(array_ops.array(stream.tok.encode(" " + target + "\n")))
    stream.ctx = array_ops.concatenate([prompt, answer])


def tree_decision(target):
    return any(marker in target for marker in (": tree ", ": mirror ", "mirror of=tree"))


def candidate_logprobs(stream, prompt, line, mx):
    """Teacher-score a response candidate without updating stream context/cache."""
    ids = stream.tok.encode(" " + line + "\n")
    continuation = stream.embed(mx.array(ids[:-1])) if len(ids) > 1 else prompt[:0]
    embedded = mx.concatenate([prompt, continuation])[None]
    logits = stream.model(mx.zeros(embedded.shape[:2], dtype=mx.int32),
                          input_embeddings=embedded).astype(mx.float32)
    selected = logits[0, len(prompt) - 1:len(prompt) - 1 + len(ids)]
    logprobs = selected - mx.logsumexp(selected, axis=-1, keepdims=True)
    values = mx.take_along_axis(logprobs, mx.array(ids, dtype=mx.int32)[:, None], axis=-1)[:, 0]
    mx.eval(values)
    token_values = values.tolist()
    return {"response": line, "token_ids": ids, "token_logprobs": token_values,
            "sum_logprob": sum(token_values), "mean_token_logprob": sum(token_values) / len(token_values)}


def compare_tree_candidates(stream, prompt, target, mx):
    target_score = candidate_logprobs(stream, prompt, target, mx)
    wait_score = candidate_logprobs(stream, prompt, "<wait>", mx)
    shared = 0
    for left, right in zip(target_score["token_ids"], wait_score["token_ids"]):
        if left != right:
            break
        shared += 1
    for score in (target_score, wait_score):
        score["first_diverging_token"] = ({"index": shared, "id": score["token_ids"][shared],
                                           "text": stream.tok.decode([score["token_ids"][shared]]),
                                           "logprob": score["token_logprobs"][shared]}
                                          if shared < len(score["token_ids"]) else None)
    return {"target": target_score, "wait": wait_score, "shared_prefix_tokens": shared,
            "target_minus_wait_first_diverging_token_logprob": (
                target_score["token_logprobs"][shared] - wait_score["token_logprobs"][shared]
                if shared < min(len(target_score["token_ids"]), len(wait_score["token_ids"])) else None),
            "caution": "Longer commands naturally have lower total sequence probability; inspect the first differing token and mean token logprob. Candidate scoring is offline teacher forcing and does not alter generated history."}


def run_condition(stream, frames, segments, targets, *, teacher_history, array_ops,
                  probe_logprobs=False, scorer=compare_tree_candidates):
    """Predict before installing any current target; words are trace labels only."""
    if stream.use_cache:
        raise ValueError("History controls require use_cache=False")
    if len(segments) != len(targets):
        raise ValueError("One target is required for every acoustic segment")
    outputs = []
    for index, ((word, first, end), target) in enumerate(zip(segments, targets)):
        started = time.perf_counter()
        # The AudioStream API accepts a word label but does not use it in its
        # decoder prompt. Pass an empty label to make this constraint explicit.
        edits = stream.feed(frames[first:end], "")
        prediction = canonical_response(edits)
        prompt = response_prefix(stream, prediction)
        output = {"index": index, "word": word, "frame_start": first, "frame_end": end,
                  "heard_prefix_frame_end": end, "prediction": prediction, "target": target,
                  "matches_target": prediction == target, "edits": edits,
                  "tree_decision": tree_decision(target), "seconds": time.perf_counter() - started,
                  "history_for_current_prediction": "source targets through previous word only" if teacher_history else "previous model predictions"}
        if probe_logprobs and output["tree_decision"]:
            output["candidate_logprobs"] = scorer(stream, prompt, target, array_ops)
        print(f"{index:02d} {word:>10} [{first}:{end}] prediction={prediction} | target={target}", flush=True)
        if teacher_history:
            # This assignment occurs after prediction/scoring of this word.
            force_prior_response(stream, prompt, target, array_ops)
        outputs.append(output)
    return outputs


def operation_scores(targets, outputs):
    def operations(lines):
        return Counter((index, edit.strip()) for index, line in enumerate(lines)
                       if line != "<wait>" for edit in line.split(" ; ") if edit.strip())
    expected = operations(targets)
    actual = operations([row["prediction"] for row in outputs])
    hit = sum((expected & actual).values())
    return {"word_exact": sum(row["matches_target"] for row in outputs), "words": len(outputs),
            "edit_hits_at_target_word": hit, "gold_edits": sum(expected.values()),
            "predicted_edits": sum(actual.values()),
            "edit_f1_at_target_word": 2 * hit / max(sum(expected.values()) + sum(actual.values()), 1),
            "tree_decisions": [{"index": row["index"], "matches_target": row["matches_target"]}
                               for row in outputs if row["tree_decision"]]}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", default="5872c713c3dfda72")
    parser.add_argument("--adapter", type=Path, default=ROOT / "adapters/audio-build")
    parser.add_argument("--client-trace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames-npy", type=Path, help="optional saved online feature override; same array in every condition")
    parser.add_argument("--probe-logprobs", action="store_true", help="additional offline target-versus-wait likelihood probes at tree/mirror target steps")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    import numpy as np
    from c5_data import FRAMES, build
    from diagnose_cached_stream import validate_features_and_segments

    splits = json.loads((ROOT / "data/audio/splits.json").read_text())
    entry = splits[args.key]
    data = build(args.key, entry)
    targets = [segment[4] for segment in data["segments"]]
    gold = [(word, first * 2, end * 2) for word, _, first, end, _ in data["segments"]]
    trace = [json.loads(line) for line in args.client_trace.read_text().splitlines() if line.strip()]
    requests = [row for row in trace if row.get("event") == "model.request"]
    recorded = [(row["word"], row["frame_start"], row["frame_end"]) for row in requests]
    if [word for word, _, _ in gold] != [word for word, _, _ in recorded]:
        raise ValueError("Controlled comparison requires identical source and recorded word sequences")
    starts = [row for row in trace if row.get("event") == "source.start"]
    if len(starts) != 1 or (starts[0].get("file") and Path(starts[0]["file"]).stem != args.key):
        raise ValueError("Recorded trace must identify one take of the requested audio key")
    feature_path = (args.frames_npy or FRAMES / f"{args.key}.npy").resolve()
    frames = np.load(feature_path, allow_pickle=False)
    validate_features_and_segments(frames, {"gold_tts": gold, "recorded_ctc": recorded})
    adapter = args.adapter.resolve()
    hashes = {name: hashlib.sha256((adapter / name).read_bytes()).hexdigest()
              for name in ("adapters.safetensors", "projector.safetensors", "adapter_config.json")}
    report = {"schema_version": 1, "mode": "offline_partition_by_prior_history_control_not_streaming",
              "is_streaming": False, "is_unseen_benchmark": False, "key": args.key, "split": entry["split"],
              "adapter_path": str(adapter), "adapter_sha256": hashes, "frames_path": str(feature_path),
              "frames_shape": list(frames.shape), "frames_dtype": str(frames.dtype),
              "frames_sha256": hashlib.sha256(feature_path.read_bytes()).hexdigest(),
              "client_trace": str(args.client_trace.resolve()),
              "client_trace_sha256": hashlib.sha256(args.client_trace.read_bytes()).hexdigest(),
              "source_targets": targets, "conditions": [],
              "controls": {"same_weights_and_features": True, "use_cache": False,
                           "transcript_words_in_decoder": False, "future_audio_supplied": False,
                           "teacher_history": "Current prediction is recorded first; only then its target replaces its response embedding for the next step. This is privileged offline supervision, never demo input.",
                           "gold_partition_caution": "Gold TTS endpoint cuts are an offline control; encoder vectors retain their original lookahead."}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    # Accelerator imports/model loading occur only after all source/cut checks.
    import mlx.core as mx
    from live_server_audio import AudioStream, BASE_MODEL

    stream = AudioStream(str(adapter), use_cache=False)
    report["model"] = BASE_MODEL
    scene = [line for line in entry["example"]["scene_before"] if isinstance(line, str)]
    for partition_name, segments in (("gold_tts", gold), ("recorded_ctc", recorded)):
        for teacher_history in (False, True):
            label = f"{partition_name}_{'teacher_prior_history' if teacher_history else 'free_history'}"
            print(f"\n{label} (OFFLINE CONTROL, cache disabled)", flush=True)
            stream.reset(scene)
            started = time.perf_counter()
            output = run_condition(stream, frames, segments, targets, teacher_history=teacher_history,
                                   array_ops=mx, probe_logprobs=args.probe_logprobs)
            report["conditions"].append({"condition": label, "partition": partition_name,
                                         "teacher_prior_history": teacher_history, "use_cache": False,
                                         "seconds": time.perf_counter() - started, "word_outputs": output,
                                         "edits": [edit for row in output for edit in row["edits"]],
                                         "scores": operation_scores(targets, output)})
            args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(f"Saved offline control: {args.out}", flush=True)


if __name__ == "__main__":
    main()
