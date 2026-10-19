"""C1, part 2: encoder frames -> projector (random, untrained) -> Qwen3-4B in MLX.

Only checks the plumbing, nothing is trained:
  1. the input_embeddings path gives the same logits as the token path (sanity check)
  2. stack 2 frames (80 ms -> 160 ms), MLP up to Qwen's hidden size (journal D7)
  3. text + audio vectors + text go through Qwen; shapes, scale, time, memory

Usage (from the project root): .venv/bin/python audio-bridge/c1_plumbing.py audio-bridge/c1_frames.npy
"""
import sys
import time

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from mlx_lm.generate import generate_step

BASE_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
STACK = 2


class Projector(nn.Module):
    """Stack STACK consecutive encoder frames, then a 2-layer MLP (D7)."""

    def __init__(self, enc_dim, llm_dim):
        super().__init__()
        self.fc1 = nn.Linear(enc_dim * STACK, llm_dim)
        self.fc2 = nn.Linear(llm_dim, llm_dim)

    def __call__(self, frames):  # (T, enc_dim) -> (T // STACK, llm_dim)
        t = frames.shape[0] // STACK * STACK
        x = frames[:t].reshape(t // STACK, -1)
        return self.fc2(nn.gelu(self.fc1(x)))


rms = lambda x: mx.sqrt(mx.mean(x.astype(mx.float32) ** 2)).item()

frames = mx.array(np.load(sys.argv[1]))
model, tok = load(BASE_MODEL)
embed = model.model.embed_tokens
llm_dim = model.args.hidden_size
print(f"encoder frames {tuple(frames.shape)} | Qwen hidden size {llm_dim}")

# 1. sanity: same logits through tokens and through input_embeddings
ids = mx.array(tok.encode("<scene>\n</scene>\n| an ->"))
a = model(ids[None])
b = model(ids[None], input_embeddings=embed(ids)[None])
print(f"[1] tokens vs input_embeddings: max |diff| of logits = {mx.abs(a - b).max().item():.2e}")

# 2. projector
mx.random.seed(0)
proj = Projector(frames.shape[1], llm_dim)
audio = proj(frames)
n_params = sum(v.size for _, v in nn.utils.tree_flatten(proj.parameters()))
print(f"[2] projector {n_params / 1e6:.1f}M params: {tuple(frames.shape)} -> {tuple(audio.shape)} "
      f"(1 vector per {80 * STACK} ms)")
print(f"    scale (RMS): text embeddings {rms(embed(ids)):.4f} | projected audio {rms(audio):.4f}")

# 3. text + audio + text through Qwen, then a few greedy tokens
before = embed(mx.array(tok.encode("<scene>\n</scene>\n")))
after = embed(mx.array(tok.encode("\n| ->")))
x = mx.concatenate([before, audio.astype(before.dtype), after])
mx.eval(x)
t0 = time.perf_counter()
out = []
for token, _ in generate_step(mx.array([], dtype=mx.uint32), model, input_embeddings=x, max_tokens=8):
    out.append(token.item() if hasattr(token, "item") else token)
dt = time.perf_counter() - t0
print(f"[3] sequence {x.shape[0]} vectors ({before.shape[0]} text + {audio.shape[0]} audio + {after.shape[0]} text)"
      f" -> 8 tokens in {dt:.2f} s: {tok.decode(out)!r}")
print(f"    peak memory {mx.get_peak_memory() / 1e9:.2f} GB")
