"""Score a model on the held-out test examples, word by word.

Usage (from data-gen/):
  uv run python evaluate.py ../data/train/<run> --adapter ../adapters/<name>   [--limit 50]
  uv run python evaluate.py ../data/train/<run>                                (base model, no LoRA)

Metrics:
  edit recall / precision  gold edit lines found / predicted lines that are right (exact text)
  lenient recall / prec.   same, but only the action and the object must match (values ignored,
                           new objects may get another name): see lenient_found
  on time                  of the found lines, emitted within 1 word of the gold word
  exact examples           every edit right, at the right word
  valid                    predicted example passes validate.py
  latency                  seconds per word
  format failures          answers that never reached a newline (counted as <wait>)
"""
import argparse
import json
import re
import time
from pathlib import Path

from make_streaming import stream_lines
from stream_model import BASE_MODEL, StreamModel
from validate import validate


def predicted_example(ex, preds):
    """Rebuild an example (utterance with markers) from per-word predictions, for the validator."""
    words, edits, commit, k = [], {}, [], 0
    for (word, _), lines in zip(stream_lines(ex), preds):
        words.append(word)
        for line in lines:
            if line.startswith("commit "):
                commit += [c.strip() for c in line[len("commit "):].split(",") if c.strip()]
                words.append("‹commit›")
            else:
                k += 1
                edits[str(k)] = line
                words.append(f"‹{k}›")
    return {"scene_before": ex["scene_before"], "utterance": " ".join(words), "edits": edits, "commit": commit}


def edit_key(line):
    """(op, detail, target) of an edit line, ignoring its values.
    "+ pot1: cylinder r=0.3" -> ("+", "cylinder", "pot1");  "pot1.scale=1.5" -> ("set", "scale", "pot1");
    "revise pot1.r=2" counts as a set, "revise pot1 dir=up by=1" as a move; "commit a, b" -> ("commit", "", (a, b))."""
    line = line.removeprefix("revise ")
    if line.startswith("commit "):
        return "commit", "", tuple(sorted(t.strip() for t in line[7:].split(",") if t.strip()))
    for op, pattern in (("+", r"\+ (\w+): (\w+)"), ("-", r"- (\w+)()"), ("move", r"(?:move )?(\w+)() dir="),
                        ("set", r"(\w+)\.(\w+)\s*[-+*]?=")):
        m = re.match(pattern, line)
        if m:
            return op, m[2], m[1]
    return "?", "", line


def lenient_found(gold_lines, pred_lines):
    """Gold edits matched by a prediction with the same action on the same object, values ignored.
    New objects may be named freely: each gold "+ name: kind" is paired with the first unpaired
    predicted "+ other: kind", and later references to name are read as other."""
    gold, pred = [edit_key(l) for l in gold_lines], [edit_key(l) for l in pred_lines]
    names, taken = {}, set()
    for op, kind, name in gold:
        if op == "+":
            other = next((p for i, p in enumerate(pred) if p[:2] == ("+", kind) and i not in taken), None)
            if other:
                taken.add(pred.index(other))
                names[name] = other[2]
    unused, found = list(pred), 0
    for op, detail, target in gold:
        target = (tuple(sorted(names.get(t, t) for t in target)) if op == "commit"
                  else names.get(target, target))
        if (op, detail, target) in unused:
            unused.remove((op, detail, target))
            found += 1
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--model", default=BASE_MODEL)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    examples = [json.loads(l) for l in (Path(args.data_dir) / "test_examples.jsonl").read_text().splitlines()]
    examples = examples[:args.limit] if args.limit else examples
    sm = StreamModel(args.model, args.adapter)
    gold_n = pred_n = found = on_time = exact = valid = n_words = lenient = failures = 0
    elapsed = 0.0
    out_rows = []
    for i, ex in enumerate(examples, 1):
        gold = stream_lines(ex)
        sm.reset(ex["scene_before"])
        preds = []
        t0 = time.time()
        for word, _ in gold:
            preds.append(sm.feed(word))
        elapsed += time.time() - t0
        n_words += len(gold)

        gold_pos = [(line, j) for j, (_, lines) in enumerate(gold) for line in lines]
        pred_pos = [(line, j) for j, lines in enumerate(preds) for line in lines]
        gold_n += len(gold_pos)
        pred_n += len(pred_pos)
        unused = list(pred_pos)
        ex_ok = len(gold_pos) == len(pred_pos)
        for line, j in gold_pos:
            match = next((p for p in unused if p[0] == line), None)
            if match:
                unused.remove(match)
                found += 1
                on_time += abs(match[1] - j) <= 1
                ex_ok &= match[1] == j
            else:
                ex_ok = False
        exact += ex_ok
        lenient += lenient_found([l for l, _ in gold_pos], [l for l, _ in pred_pos])
        failures += sm.format_failures
        errors, _ = validate(predicted_example(ex, preds), None)
        valid += not errors
        out_rows.append({"utterance": ex["utterance"], "gold": [l for l, _ in gold_pos],
                         "pred": [l for l, _ in pred_pos], "exact": ex_ok, "errors": errors})
        print(f"{i}/{len(examples)} exact={ex_ok} | {' ; '.join(l for l, _ in pred_pos)[:110]}")

    n = len(examples)
    print(f"\n== {args.adapter or 'base model (no LoRA)'} on {n} test examples")
    print(f"edit recall     {100 * found / max(gold_n, 1):.0f}%  ({found}/{gold_n})")
    print(f"edit precision  {100 * found / max(pred_n, 1):.0f}%  ({found}/{pred_n})")
    print(f"lenient recall  {100 * lenient / max(gold_n, 1):.0f}%  ({lenient}/{gold_n})")
    print(f"lenient prec.   {100 * lenient / max(pred_n, 1):.0f}%  ({lenient}/{pred_n})")
    print(f"on time (±1)    {100 * on_time / max(found, 1):.0f}% of the found edits")
    print(f"exact examples  {100 * exact / n:.0f}%  ({exact}/{n})")
    print(f"valid           {100 * valid / n:.0f}%  ({valid}/{n})")
    print(f"latency         {elapsed / max(n_words, 1):.2f} s per word")
    print(f"format failures {failures} of {n_words} words")
    name = Path(args.adapter).name if args.adapter else "base"
    report = Path(args.data_dir) / f"eval_{name}.jsonl"
    report.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in out_rows) + "\n")
    print(f"details: {report}")


if __name__ == "__main__":
    main()
