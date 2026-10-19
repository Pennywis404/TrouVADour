"""C5d: stream the audio model on the 150 test examples, word by word, and write an eval file in the
same format as data-gen/evaluate.py, so data-gen/score_scene.mjs scores audio and text models alike.

Usage (from the project root):
  .venv/bin/python audio-bridge/c5_eval.py [--adapter adapters/audio-build] [--limit N]
  cd data-gen && node score_scene.mjs ../data/train/20261017-174314-norm/test_examples.jsonl \\
      ../data/train/20261017-174314-norm/eval_v3-850.jsonl ../data/train/20261017-174314-norm/eval_audio-build.jsonl
Writes data/train/20261017-174314-norm/eval_<adapter name>.jsonl  {utterance, gold, pred, pred_words, exact, errors}
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.generate import generate_step

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data-gen"))
from c5_data import FRAMES, build  # noqa: E402
from make_streaming import stream_lines  # noqa: E402
from validate import validate  # noqa: E402
from evaluate import predicted_example  # noqa: E402

TEST_DIR = ROOT / "data/train/20261017-174314-norm"
BASE_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
STACK = 2

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", default=str(ROOT / "adapters/audio-build"))
ap.add_argument("--limit", type=int, default=None)
args = ap.parse_args()


class Projector(nn.Module):  # same as c4_hear.py / c5_build.py
    def __init__(self, enc_dim, llm_dim):
        super().__init__()
        self.fc1 = nn.Linear(enc_dim * STACK, llm_dim)
        self.fc2 = nn.Linear(llm_dim, llm_dim)

    def __call__(self, frames):
        t = frames.shape[0] // STACK * STACK
        return self.fc2(nn.gelu(self.fc1(frames[:t].reshape(t // STACK, -1))))


def spoken(utterance):  # same as c2_generate.spoken
    import re
    text = re.sub(r"\s*‹[^›]*›\s*", " ", utterance)
    return re.sub(r"\s+", " ", re.sub(r"\s+([,.!?])", r"\1", text)).strip()


model, tok = load(BASE_MODEL, adapter_path=args.adapter)
proj = Projector(512, model.args.hidden_size)
proj.load_weights(str(Path(args.adapter) / "projector.safetensors"))
embed = model.model.embed_tokens
dtype = embed(mx.array([0])).dtype
E_BAR, E_ARROW = embed(mx.array(tok.encode("|"))), embed(mx.array(tok.encode(" ->")))

splits = json.loads((ROOT / "data/audio/splits.json").read_text())
examples = [json.loads(l) for l in (TEST_DIR / "test_examples.jsonl").read_text().splitlines()]
examples = examples[: args.limit] if args.limit else examples

rows, t0, n_words = [], time.time(), 0
gold_n = pred_n = found = exact_n = valid_n = 0
for i, ex in enumerate(examples, 1):
    key = hashlib.sha1(spoken(ex["utterance"]).encode()).hexdigest()[:16]
    assert splits[key]["split"] == "test", f"{key} is not a test example"
    d = build(key, splits[key])
    audio = proj(mx.array(np.load(FRAMES / f"{key}.npy").astype(np.float32))).astype(dtype)
    ctx = embed(mx.array(tok.encode(d["scene"])))
    preds = []  # per word: list of edit lines
    for _, _, v0, v1, _ in d["segments"]:
        ctx = mx.concatenate([ctx, E_BAR, audio[v0:v1], E_ARROW])
        out = []
        for token, _ in generate_step(mx.array([], dtype=mx.uint32), model, input_embeddings=ctx, max_tokens=128):
            out.append(token.item() if hasattr(token, "item") else token)
            if "\n" in tok.decode(out[-1:]):
                break
        text = tok.decode(out)
        line = text.split("\n")[0].strip() if "\n" in text else "<wait>"  # runaway answer = wait
        preds.append([] if line in ("", "<wait>") else [e.strip() for e in line.split(" ; ") if e.strip()])
        ctx = mx.concatenate([ctx, embed(mx.array(tok.encode(" " + (" ; ".join(preds[-1]) or "<wait>") + "\n")))])
    n_words += len(preds)

    gold = stream_lines(ex)
    gold_pos = [(l, j) for j, (_, ls) in enumerate(gold) for l in ls]
    pred_pos = [(l, j) for j, ls in enumerate(preds) for l in ls]
    unused, ok = list(pred_pos), len(gold_pos) == len(pred_pos)
    for l, j in gold_pos:
        m = next((p for p in unused if p[0] == l), None)
        if m:
            unused.remove(m)
            found += 1
            ok &= m[1] == j
        else:
            ok = False
    gold_n, pred_n, exact_n = gold_n + len(gold_pos), pred_n + len(pred_pos), exact_n + ok
    errors, _ = validate(predicted_example(ex, preds), None)
    valid_n += not errors
    rows.append({"utterance": ex["utterance"], "gold": [l for l, _ in gold_pos], "pred": [l for l, _ in pred_pos],
                 "pred_words": [j for _, j in pred_pos], "exact": ok, "errors": errors})
    if i % 10 == 0 or i == len(examples):
        print(f"{i}/{len(examples)}  {(time.time() - t0) / n_words:.2f} s/word  exact so far {exact_n}/{i}", flush=True)

name = Path(args.adapter).name
report = TEST_DIR / f"eval_{name}.jsonl"
report.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n")
n = len(examples)
print(f"\n== {name} (audio) on {n} test examples")
print(f"edit recall     {100 * found / max(gold_n, 1):.0f}%  ({found}/{gold_n})")
print(f"edit precision  {100 * found / max(pred_n, 1):.0f}%  ({found}/{pred_n})")
print(f"exact examples  {100 * exact_n / n:.0f}%  ({exact_n}/{n})")
print(f"valid           {100 * valid_n / n:.0f}%  ({valid_n}/{n})")
print(f"details: {report}")
