"""C4, Stage 1 "HEAR": train the projector alone (Qwen frozen) to make Qwen transcribe the audio.

Sequence:  "<audio>" + projector(encoder frames) + "</audio>\\n" + transcript + <eos>
Loss only on the transcript. The transcript is the sentence as heard (lowercase words, the
same normalization as the streaming training data). If Qwen can write what was said from the
projected frames, it "hears": that is the goal of stage 1 (journal, training in two stages).

Usage (from the project root, after c3_frames.py):
  .venv/bin/python audio-bridge/c4_hear.py --steps 20 --eval-n 5        # smoke test (~1 min)
  .venv/bin/python audio-bridge/c4_hear.py --overfit 8 --steps 150 --batch 8 --eval-n 8 --lr 1e-3   # sanity check
  .venv/bin/python audio-bridge/c4_hear.py                              # real run
Writes adapters/projector-hear/projector.safetensors (best valid loss) + config.json + log.txt
"""
import argparse
import json
import math
import random
import re
import time
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from mlx_lm import load
from mlx_lm.generate import generate_step

ROOT = Path(__file__).resolve().parent.parent
FRAMES = ROOT / "data/audio/eleven_v3_frames"
BASE_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
STACK = 2  # 2 frames of 80 ms -> 1 vector per 160 ms (journal D7)

ap = argparse.ArgumentParser()
ap.add_argument("--epochs", type=float, default=3)
ap.add_argument("--steps", type=int, default=None, help="overrides --epochs")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--lr", type=float, default=5e-4)
ap.add_argument("--eval-every", type=int, default=100)
ap.add_argument("--eval-n", type=int, default=49, help="valid examples decoded for the WER")
ap.add_argument("--out", default=str(ROOT / "adapters/projector-hear"))
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-wandb", action="store_true", help="do not log to W&B (data-gen/watch.py reads W&B)")
ap.add_argument("--overfit", type=int, default=0, help="sanity check: train AND evaluate on the first N train examples")
args = ap.parse_args()


class Projector(nn.Module):
    """Stack STACK consecutive encoder frames, then a 2-layer MLP (D7). Same as c1_plumbing."""

    def __init__(self, enc_dim, llm_dim):
        super().__init__()
        self.fc1 = nn.Linear(enc_dim * STACK, llm_dim)
        self.fc2 = nn.Linear(llm_dim, llm_dim)

    def __call__(self, frames):  # (T, enc_dim) -> (T // STACK, llm_dim)
        t = frames.shape[0] // STACK * STACK
        return self.fc2(nn.gelu(self.fc1(frames[:t].reshape(t // STACK, -1))))


def wer(ref, hyp):
    d = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, d[0] = d[0], i
        for j, h in enumerate(hyp, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r != h))
    return d[-1], len(ref)


# ---- data -------------------------------------------------------------------------------
splits = json.loads((ROOT / "data/audio/splits.json").read_text())
data = {"train": [], "valid": []}
for key, v in splits.items():
    if v["split"] in data and (FRAMES / f"{key}.npy").exists():
        data[v["split"]].append((key, " ".join(v["words"])))
if args.overfit:  # the pipeline is right only if it can learn these few by heart
    data = {"train": data["train"][:args.overfit], "valid": data["train"][:args.overfit]}
print(f"train {len(data['train'])} | valid {len(data['valid'])} (with frames)")

model, tok = load(BASE_MODEL)
model.freeze()
embed = model.model.embed_tokens
eos = tok.eos_token_id
prefix = embed(mx.array(tok.encode("<audio>")))
suffix = embed(mx.array(tok.encode("</audio>\n")))
dtype = prefix.dtype

mx.random.seed(args.seed)
proj = Projector(512, model.args.hidden_size)
mx.eval(proj.parameters())
frames_cache = {}


def frames(key):
    if key not in frames_cache:
        frames_cache[key] = mx.array(np.load(FRAMES / f"{key}.npy").astype(np.float32))
    return frames_cache[key]


def build(batch):
    """Padded input embeddings, targets and loss mask for a batch of (key, transcript)."""
    seqs, tgts, starts = [], [], []
    for key, text in batch:
        tgt = tok.encode(" " + text) + [eos]
        audio = proj(frames(key)).astype(dtype)
        x = mx.concatenate([prefix, audio, suffix, embed(mx.array(tgt[:-1]))])
        seqs.append(x)
        tgts.append(tgt)
        starts.append(prefix.shape[0] + audio.shape[0] + suffix.shape[0] - 1)
    L = max(s.shape[0] for s in seqs)
    x = mx.stack([mx.pad(s, [(0, L - s.shape[0]), (0, 0)]) for s in seqs])
    y = np.zeros((len(batch), L), dtype=np.int32)
    m = np.zeros((len(batch), L), dtype=np.float32)
    for b, (tgt, s) in enumerate(zip(tgts, starts)):
        y[b, s:s + len(tgt)] = tgt
        m[b, s:s + len(tgt)] = 1
    return x, mx.array(y), mx.array(m)


def loss_fn(proj_, batch):
    x, y, m = build(batch)
    logits = model(mx.zeros(x.shape[:2], dtype=mx.int32), input_embeddings=x).astype(mx.float32)
    ce = nn.losses.cross_entropy(logits, y) * m
    return ce.sum() / m.sum()


def transcribe(key, max_tokens=60):
    x = mx.concatenate([prefix, proj(frames(key)).astype(dtype), suffix])
    out = []
    for token, _ in generate_step(mx.array([], dtype=mx.uint32), model, input_embeddings=x, max_tokens=max_tokens):
        t = token.item() if hasattr(token, "item") else token
        if t == eos:
            break
        out.append(t)
    return tok.decode(out)


def evaluate(n_decode):
    val = data["valid"]
    losses = [loss_fn(proj, val[i:i + args.batch]).item() for i in range(0, len(val), args.batch)]
    err = words = 0
    samples = []
    for key, text in val[:n_decode]:
        hyp = re.sub(r"[^a-z' ]+", " ", transcribe(key).lower()).split()
        e, n = wer(text.split(), hyp)
        err, words = err + e, words + n
        samples.append((text, " ".join(hyp)))
    return sum(losses) / len(losses), err / max(words, 1), samples


# ---- training ---------------------------------------------------------------------------
steps = args.steps or math.ceil(args.epochs * len(data["train"]) / args.batch)
warmup = min(100, steps // 10)
schedule = optim.join_schedules([optim.linear_schedule(1e-7, args.lr, warmup),
                                 optim.cosine_decay(args.lr, max(steps - warmup, 1), args.lr / 10)], [warmup])
opt = optim.AdamW(learning_rate=schedule, weight_decay=0.01)
step_fn = nn.value_and_grad(proj, loss_fn)

out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
log = (out / "log.txt").open("w")
wb = None
if not args.no_wandb:
    import wandb
    # same keys as the mlx_lm runs, so data-gen/watch.py shows this run too
    wb = wandb.init(project="voice-cad", name=out.name, job_type="projector-hear", dir=str(out),
                    config={**vars(args), "iters": steps, "learning_rate": args.lr, "batch_size": args.batch,
                            "adapter_path": str(out), "base_model": BASE_MODEL, "stack": STACK})


def report(msg):
    print(msg, flush=True)
    log.write(msg + "\n")
    log.flush()


vl, vw, samples = evaluate(min(args.eval_n, 10))
report(f"step 0 (random projector): valid loss {vl:.3f} | WER {100 * vw:.0f}% on {min(args.eval_n, 10)} | e.g. {samples[0][1]!r}")
if wb:
    wb.log({"iteration": 0, "val_loss": vl, "wer": vw}, step=0)

rng = random.Random(args.seed)
order, best, t0, recent = [], float("inf"), time.time(), []
for step in range(1, steps + 1):
    if len(order) < args.batch:
        order += rng.sample(data["train"], len(data["train"]))
    batch, order = order[:args.batch], order[args.batch:]
    loss, grads = step_fn(proj, batch)
    opt.update(proj, grads)
    mx.eval(proj.parameters(), opt.state, loss)
    recent.append(loss.item())
    if step % 25 == 0:
        report(f"step {step}/{steps}  train loss {sum(recent) / len(recent):.3f}  {(time.time() - t0) / step:.2f} s/step")
        if wb:
            wb.log({"iteration": step, "train_loss": sum(recent) / len(recent),
                    "iterations_per_second": step / (time.time() - t0), "peak_memory": mx.get_peak_memory() / 1e9}, step=step)
        recent = []
    if step % args.eval_every == 0 or step == steps:
        n = args.eval_n if step == steps else min(args.eval_n, 10)
        vl, vw, samples = evaluate(n)
        tag = ""
        if vl < best:
            best = vl
            proj.save_weights(str(out / "projector.safetensors"))
            tag = "  (saved)"
        report(f"  valid loss {vl:.3f} | WER {100 * vw:.0f}% on {n}{tag}")
        if wb:
            wb.log({"iteration": step, "val_loss": vl, "wer": vw, "wer_n": n}, step=step)

report("\nexamples (said -> heard):")
for said, heard in samples[:8]:
    report(f"  {said}\n  -> {heard}")
(out / "config.json").write_text(json.dumps({
    "base_model": BASE_MODEL, "stack": STACK, "enc_dim": 512, "llm_dim": model.args.hidden_size,
    "prefix": "<audio>", "suffix": "</audio>\n", "steps": steps, "batch": args.batch, "lr": args.lr,
    "best_valid_loss": best, "final_valid_wer": vw, "frames": "FastConformer 480 ms lookahead, ElevenLabs v3 audio"}, indent=2))
report(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")
if wb:
    wb.summary["final_valid_wer"], wb.summary["best_valid_loss"] = vw, best
    wb.finish()
