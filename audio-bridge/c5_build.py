"""C5, Stage 2 "BUILD": audio -> <wait> / edits, word by word (option A).

Starts from the stage-1 projector (adapters/projector-hear), trains it further together with a
fresh LoRA on Qwen (rank 8, scale 20, last 16 layers: same as the text model v0.1).
Sequence (c5_data.py):  scene text, then per word  "|" + audio vectors + " ->" + " answer\\n"
Loss only on the answers. Evaluation streams word by word like the text model (stream_model.py):
the model answers after each word, then the canonical answer is written into the context.

Usage (from the project root):
  .venv/bin/python audio-bridge/c5_build.py --overfit 8 --steps 150 --eval-n 8 --lr 1e-4 --no-wandb   # sanity check
  .venv/bin/python audio-bridge/c5_build.py                                                         # real run
Writes adapters/audio-build/ : adapters.safetensors + adapter_config.json (LoRA, loadable by mlx_lm),
                               projector.safetensors, config.json, log.txt
"""
import argparse
import json
import math
import random
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx.utils import tree_flatten
from mlx_lm import load
from mlx_lm.generate import generate_step
from mlx_lm.tuner.utils import linear_to_lora_layers

from c5_data import FRAMES, load_split

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
STACK = 2
LORA = {"rank": 8, "scale": 20.0, "dropout": 0.0}
NUM_LAYERS = 16

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--steps", type=int, default=None, help="overrides --epochs")
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--eval-every", type=int, default=200)
ap.add_argument("--eval-n", type=int, default=20, help="valid examples streamed for the word-level score")
ap.add_argument("--projector", default=str(ROOT / "adapters/projector-hear/projector.safetensors"))
ap.add_argument("--out", default=str(ROOT / "adapters/audio-build"))
ap.add_argument("--overfit", type=int, default=0, help="sanity check: train AND evaluate on the first N train examples")
ap.add_argument("--no-wandb", action="store_true")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()


class Projector(nn.Module):  # same as c4_hear.py
    def __init__(self, enc_dim, llm_dim):
        super().__init__()
        self.fc1 = nn.Linear(enc_dim * STACK, llm_dim)
        self.fc2 = nn.Linear(llm_dim, llm_dim)

    def __call__(self, frames):
        t = frames.shape[0] // STACK * STACK
        return self.fc2(nn.gelu(self.fc1(frames[:t].reshape(t // STACK, -1))))


class Bundle(nn.Module):
    """What is trained: the LoRA layers inside Qwen + the projector."""

    def __init__(self, model, proj):
        super().__init__()
        self.model, self.proj = model, proj


# ---- model ------------------------------------------------------------------------------
model, tok = load(BASE_MODEL)
model.freeze()
linear_to_lora_layers(model, NUM_LAYERS, LORA)
proj = Projector(512, model.args.hidden_size)
proj.load_weights(args.projector)
bundle = Bundle(model, proj)
embed = model.model.embed_tokens
dtype = embed(mx.array([0])).dtype
n_train = sum(v.size for _, v in tree_flatten(bundle.trainable_parameters()))
print(f"trainable parameters: {n_train / 1e6:.1f}M (LoRA + projector)")

T_BAR, T_ARROW = tok.encode("|"), tok.encode(" ->")
E_BAR, E_ARROW = embed(mx.array(T_BAR)), embed(mx.array(T_ARROW))

# ---- data -------------------------------------------------------------------------------
train, valid = load_split("train"), load_split("valid")
if args.overfit:
    train = train[: args.overfit]
    valid = train
print(f"train {len(train)} | valid {len(valid)}")
frames_cache = {}


def frames(key):
    if key not in frames_cache:
        frames_cache[key] = mx.array(np.load(FRAMES / f"{key}.npy").astype(np.float32))
    return frames_cache[key]


def build(key, d):
    """Input embeddings (L, D), labels (L,) and loss mask (L,) for one example."""
    audio = proj(frames(key)).astype(dtype)
    chunks, labels, mask = [embed(mx.array(tok.encode(d["scene"])))], [], []
    pos = chunks[0].shape[0]
    for _, _, v0, v1, answer in d["segments"]:
        ids = tok.encode(" " + answer + "\n")
        chunks += [E_BAR, audio[v0:v1], E_ARROW, embed(mx.array(ids))]
        pos += E_BAR.shape[0] + (v1 - v0) + E_ARROW.shape[0]
        labels.append((pos - 1, ids))  # the position before the answer predicts its first token
        pos += len(ids)
    x = mx.concatenate(chunks)
    y = np.zeros(x.shape[0], dtype=np.int32)
    m = np.zeros(x.shape[0], dtype=np.float32)
    for start, ids in labels:
        y[start:start + len(ids)] = ids
        m[start:start + len(ids)] = 1
    return x, y, m


def loss_fn(b, batch):
    built = [build(k, d) for k, d in batch]
    L = max(x.shape[0] for x, _, _ in built)
    x = mx.stack([mx.pad(e, [(0, L - e.shape[0]), (0, 0)]) for e, _, _ in built])
    y = mx.array(np.stack([np.pad(t, (0, L - len(t))) for _, t, _ in built]))
    m = mx.array(np.stack([np.pad(t, (0, L - len(t))) for _, _, t in built]))
    logits = b.model(mx.zeros(x.shape[:2], dtype=mx.int32), input_embeddings=x).astype(mx.float32)
    return (nn.losses.cross_entropy(logits, y) * m).sum() / m.sum()


def stream(key, d, max_tokens=64):
    """Word by word: the model answers after each word; the canonical answer goes into the context."""
    audio = proj(frames(key)).astype(dtype)
    ctx = embed(mx.array(tok.encode(d["scene"])))
    preds = []
    for _, _, v0, v1, _ in d["segments"]:
        ctx = mx.concatenate([ctx, E_BAR, audio[v0:v1], E_ARROW])
        out = []
        for token, _ in generate_step(mx.array([], dtype=mx.uint32), model, input_embeddings=ctx, max_tokens=max_tokens):
            out.append(token.item() if hasattr(token, "item") else token)
            if "\n" in tok.decode(out[-1:]):
                break
        text = tok.decode(out)
        line = text.split("\n")[0].strip() if "\n" in text else "<wait>"  # runaway answer = wait
        preds.append(line)
        ctx = mx.concatenate([ctx, embed(mx.array(tok.encode(" " + line + "\n")))])
    return preds


def evaluate(n):
    """Valid loss + word-level scores on n streamed examples."""
    losses = [loss_fn(bundle, valid[i:i + args.batch]).item() for i in range(0, len(valid), args.batch)]
    words = right = edits_gold = edits_hit = exact = 0
    sample = None
    for key, d in valid[:n]:
        gold = [s[4] for s in d["segments"]]
        pred = stream(key, d)
        words += len(gold)
        right += sum(g == p for g, p in zip(gold, pred))
        exact += gold == pred
        for g, p in zip(gold, pred):
            if g != "<wait>":
                edits_gold += 1
                edits_hit += g == p
        if sample is None and any(g != "<wait>" for g in gold):
            sample = [(s[0], g, p) for s, g, p in zip(d["segments"], gold, pred)]
    return {"val_loss": sum(losses) / len(losses), "word_acc": right / max(words, 1),
            "edit_recall": edits_hit / max(edits_gold, 1), "exact": exact / max(n, 1)}, sample


# ---- training ---------------------------------------------------------------------------
steps = args.steps or math.ceil(args.epochs * len(train) / args.batch)
warmup = min(100, steps // 10)
schedule = optim.join_schedules([optim.linear_schedule(1e-7, args.lr, warmup),
                                 optim.cosine_decay(args.lr, max(steps - warmup, 1), args.lr / 10)], [warmup])
opt = optim.AdamW(learning_rate=schedule, weight_decay=0.0)
step_fn = nn.value_and_grad(bundle, loss_fn)

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
log = (out / "log.txt").open("w")
wb = None
if not args.no_wandb:
    import wandb
    wb = wandb.init(project="voice-cad", name=out.name, job_type="audio-build", dir=str(out),
                    config={**vars(args), "iters": steps, "learning_rate": args.lr, "batch_size": args.batch,
                            "num_layers": NUM_LAYERS, "adapter_path": str(out), "base_model": BASE_MODEL})


def report(msg):
    print(msg, flush=True)
    log.write(msg + "\n")
    log.flush()


def fmt(s):
    return (f"valid loss {s['val_loss']:.3f} | word acc {100 * s['word_acc']:.0f}% | "
            f"edit recall {100 * s['edit_recall']:.0f}% | exact {100 * s['exact']:.0f}%")


def save():
    mx.save_safetensors(str(out / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    proj.save_weights(str(out / "projector.safetensors"))
    (out / "adapter_config.json").write_text(json.dumps(
        {"fine_tune_type": "lora", "num_layers": NUM_LAYERS, "lora_parameters": LORA, "model": BASE_MODEL}, indent=2))


rng = random.Random(args.seed)
order, best, t0, recent = [], float("inf"), time.time(), []
for step in range(1, steps + 1):
    if len(order) < args.batch:
        order += rng.sample(train, len(train))
    batch, order = order[:args.batch], order[args.batch:]
    loss, grads = step_fn(bundle, batch)
    opt.update(bundle, grads)
    mx.eval(bundle.trainable_parameters(), opt.state, loss)
    recent.append(loss.item())
    if step % 25 == 0:
        report(f"step {step}/{steps}  train loss {sum(recent) / len(recent):.3f}  {(time.time() - t0) / step:.2f} s/step")
        if wb:
            wb.log({"iteration": step, "train_loss": sum(recent) / len(recent),
                    "iterations_per_second": step / (time.time() - t0), "peak_memory": mx.get_peak_memory() / 1e9}, step=step)
        recent = []
    if step % args.eval_every == 0 or step == steps:
        n = args.eval_n if step == steps else min(args.eval_n, 5)
        s, sample = evaluate(n)
        tag = ""
        if s["val_loss"] < best:
            best = s["val_loss"]
            save()
            tag = "  (saved)"
        report(f"  {fmt(s)} on {n}{tag}")
        if wb:
            wb.log({"iteration": step, **s}, step=step)

report("\nexample (word: gold | predicted):")
for word, g, p in sample or []:
    report(f"  {word:>10}: {g} | {p}{'' if g == p else '   <-- differs'}")
(out / "config.json").write_text(json.dumps({**vars(args), "steps": steps, "best_valid_loss": best, "final": s}, indent=2))
report(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
if wb:
    wb.summary.update({"best_valid_loss": best, **{f"final_{k}": v for k, v in s.items()}})
    wb.finish()
