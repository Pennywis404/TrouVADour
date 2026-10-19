"""LoRA training with the loss on the model's answers only.

Same as `mlx_lm lora --config <file>` (mlx-lm 0.32.0: LoRA layers, W&B, checkpoints, adapter_config),
except that only the tokens the model must write count in the loss: the answer after "->" on each
word line, newline included. The scene and the user's words are context, not targets.
With "loss": "all" in the config it behaves exactly like mlx_lm lora (every token counts).

Usage (from the project root):
  uv run python data-gen/train.py --config data-gen/lora_v2.json
"""
import argparse
import json
import re
import types
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import lora
from mlx_lm.tuner import datasets, trainer

ANSWER = re.compile(r"^\| [^\n]* ->( [^\n]*\n)", re.M)  # " edits\n" or " <wait>\n" after each word


def answer_mask(tokenizer, text):
    """(token ids + eos, 1 for tokens inside an answer else 0)."""
    enc = tokenizer._tokenizer(text, return_offsets_mapping=True)
    ids, offsets = list(enc["input_ids"]), enc["offset_mapping"]
    spans = [m.span(1) for m in ANSWER.finditer(text)]
    mask, k = [], 0
    for start, end in offsets:
        while k < len(spans) and spans[k][1] <= start:
            k += 1
        mask.append(int(k < len(spans) and start < spans[k][1] and end > spans[k][0]))
    if ids[-1] != tokenizer.eos_token_id:
        ids.append(tokenizer.eos_token_id)
        mask.append(0)
    return ids, mask


def masked_loss(model, batch, mask):
    logits = model(batch[:, :-1])
    m = mask[:, 1:]  # mask of each target token
    ce = nn.losses.cross_entropy(logits, batch[:, 1:]) * m
    ntoks = m.sum()
    return ce.astype(mx.float32).sum() / ntoks, ntoks


def masked_batches(dataset, batch_size, max_seq_length, loop=False, seed=None, comm_group=None):
    """mlx-lm's iterate_batches (length-sorted fixed batches, shuffled order), carrying the mask."""
    idx = sorted(range(len(dataset)), key=lambda i: len(dataset[i][0]))
    batches = [idx[i:i + batch_size] for i in range(0, len(idx) - batch_size + 1, batch_size)]
    if seed is not None:
        np.random.seed(seed)
    while True:
        for b in np.random.permutation(len(batches)):
            items = [dataset[j] for j in batches[b]]
            width = min(1 + 32 * ((max(len(ids) for ids, _ in items) + 31) // 32), max_seq_length)
            tok = np.zeros((batch_size, width), np.int32)
            msk = np.zeros((batch_size, width), np.float32)
            for row, (ids, mask) in enumerate(items):
                n = min(len(ids), width)
                tok[row, :n], msk[row, :n] = ids[:n], mask[:n]
            yield mx.array(tok), mx.array(msk)
        if not loop:
            break


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = json.load(open(ap.parse_args().config))
    args = {**lora.CONFIG_DEFAULTS, **cfg}

    if args.pop("loss", "answers") == "answers":
        datasets.TextDataset.process = lambda self, d: answer_mask(self.tokenizer, d[self.text_key])
        lora.train = partial(trainer.train, loss=masked_loss, iterate_batches=masked_batches)
    lora.run(types.SimpleNamespace(**args))


if __name__ == "__main__":
    main()
