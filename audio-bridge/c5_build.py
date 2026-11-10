"""C5 stage-2 audio BUILD training, with optional CTC-boundary adaptation.

Warm-start both the existing LoRA and projector while preserving old weights:
  .venv/bin/python audio-bridge/c5_build.py \
      --resume-adapter adapters/audio-build \
      --boundaries-json data/runs/boundary-calibration-20261110-a1/paired_boundaries.json \
      --out adapters/audio-build-ctc-20261110 --steps 200 --batch 4 --lr 1e-5 \
      --eval-every 50 --eval-n 13 --no-wandb

An explicit manifest restricts training/validation to its original TRAIN/VALID
keys. Step zero is saved to a new output directory. Checkpoints are selected by
fixed-DEV edit F1, with lower DEV loss breaking a tie. Importing this module
never imports MLX, loads model weights, or starts training.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import random
import time

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL = "mlx-community/Qwen3-4B-Instruct-2507-4bit"
STACK = 2
LORA = {"rank": 8, "scale": 20.0, "dropout": 0.0}
NUM_LAYERS = 16


def edit_counts(gold, pred):
    """Match individual edit operations at the same word, including duplicates."""
    def operations(lines):
        return Counter((index, edit.strip()) for index, line in enumerate(lines)
                       if line not in ("", "<wait>") for edit in line.split(" ; ") if edit.strip())
    expected, actual = operations(gold), operations(pred)
    return sum((expected & actual).values()), sum(expected.values()), sum(actual.values())


def better_checkpoint(candidate, best):
    """Prefer held-out edit F1; use loss only to break an F1 tie."""
    if not all(math.isfinite(candidate[key]) for key in ("edit_f1", "val_loss")):
        raise ValueError("Checkpoint selection requires finite DEV F1 and loss")
    return (candidate["edit_f1"] > best["edit_f1"] + 1e-12 or
            (abs(candidate["edit_f1"] - best["edit_f1"]) <= 1e-12 and candidate["val_loss"] < best["val_loss"]))


def untimed_operations(lines):
    return [edit.strip() for line in lines if line not in ("", "<wait>")
            for edit in line.split(" ; ") if edit.strip()]


def better_causal_checkpoint(candidate, best, baseline):
    """Recover tree operations while retaining baseline general DEV quality."""
    if candidate["general_edit_f1"] + 1e-12 < baseline["general_edit_f1"]:
        return False
    rank = lambda scores: (scores["tree_case_edit_f1"], scores["general_edit_f1"], -scores["val_loss"])
    return rank(candidate) > rank(best)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--steps", type=int, default=None, help="overrides --epochs")
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--eval-n", type=int, default=13, help="same fixed VALID examples at every evaluation")
    parser.add_argument("--projector", default=None, help="defaults to resumed projector, or stage-1 projector for a fresh run")
    parser.add_argument("--resume-adapter", default=None, help="existing compatible LoRA/projector directory; never overwritten")
    parser.add_argument("--boundaries-json", default=None, help="paired TRAIN/VALID boundary manifest; restricts selected keys")
    parser.add_argument("--causal-boundaries-json", default=None, help="causally retimed CTC manifest; all supplied DEV cases are evaluated")
    parser.add_argument("--out", required=True, help="new or empty checkpoint directory")
    parser.add_argument("--overfit", type=int, default=0, help="fresh-run sanity check: train/evaluate on first N TRAIN examples")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if (args.batch < 1 or args.eval_every < 1 or args.eval_n < 1 or args.overfit < 0
            or args.steps is not None and args.steps < 1 or not math.isfinite(args.lr) or args.lr <= 0
            or not math.isfinite(args.epochs) or args.epochs <= 0):
        parser.error("batch, steps, eval intervals, learning rate and epochs must be positive")
    if args.boundaries_json and args.causal_boundaries_json:
        parser.error("Choose one boundary manifest format")
    if (args.boundaries_json or args.causal_boundaries_json) and args.overfit:
        parser.error("--overfit cannot reuse TRAIN as DEV during boundary adaptation")
    out = Path(args.out).resolve()
    resume = Path(args.resume_adapter).resolve() if args.resume_adapter else None
    protected = [ROOT / "adapters/audio-build", ROOT / "adapters/projector-hear"]
    if resume is not None:
        protected.append(resume)
    if any(out == path.resolve() or out in path.resolve().parents or path.resolve() in out.parents for path in protected):
        parser.error("--out must be separate from original/resumed weight directories")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error("--out must be new or empty; existing artifacts are preserved")
    if resume is not None:
        config = json.loads((resume / "adapter_config.json").read_text())
        if (config.get("fine_tune_type") != "lora" or config.get("num_layers") != NUM_LAYERS
                or config.get("lora_parameters") != LORA or config.get("model") != BASE_MODEL):
            parser.error("Resume adapter must match base model, LoRA parameters and layer count")
    args.projector = args.projector or str((resume if resume is not None else ROOT / "adapters/projector-hear") / "projector.safetensors")
    return args


def main(argv=None):
    args = parse_args(argv)
    # Data/manifest checks precede model loading. Accelerator imports happen
    # only when the CLI is explicitly executed.
    from c5_data import FRAMES, load_split
    if args.causal_boundaries_json:
        from causal_tree_data import load_split as load_causal_split
        train = load_causal_split("train", args.causal_boundaries_json)
        valid = load_causal_split("valid", args.causal_boundaries_json)
        args.eval_n = len(valid)
    else:
        train = load_split("train", args.boundaries_json)
        valid = load_split("valid", args.boundaries_json)
    if args.overfit:
        train, valid = train[:args.overfit], train[:args.overfit]
    if not train or not valid:
        raise ValueError("Both TRAIN and DEV require at least one example")
    valid = valid[:args.eval_n]
    print(f"train {len(train)} | fixed valid {len(valid)}", flush=True)

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as optim
    import numpy as np
    from mlx.utils import tree_flatten
    from mlx_lm import load
    from mlx_lm.generate import generate_step
    from mlx_lm.tuner.utils import linear_to_lora_layers

    class Projector(nn.Module):
        def __init__(self, enc_dim, llm_dim):
            super().__init__()
            self.fc1 = nn.Linear(enc_dim * STACK, llm_dim)
            self.fc2 = nn.Linear(llm_dim, llm_dim)

        def __call__(self, frames):
            t = frames.shape[0] // STACK * STACK
            return self.fc2(nn.gelu(self.fc1(frames[:t].reshape(t // STACK, -1))))

    class Bundle(nn.Module):
        def __init__(self, model, proj):
            super().__init__()
            self.model, self.proj = model, proj

    mx.random.seed(args.seed)
    model, tok = load(BASE_MODEL)
    model.freeze()
    linear_to_lora_layers(model, NUM_LAYERS, LORA)
    if args.resume_adapter:
        weights = mx.load(str(Path(args.resume_adapter) / "adapters.safetensors"))
        expected = dict(tree_flatten(model.trainable_parameters()))
        if set(weights) != set(expected) or any(weights[key].shape != expected[key].shape for key in expected):
            raise ValueError("Resume LoRA tensor names/shapes do not match the trainable adapter")
        model.load_weights(list(weights.items()), strict=False)
    proj = Projector(512, model.args.hidden_size)
    proj.load_weights(args.projector)
    bundle = Bundle(model, proj)
    embed = model.model.embed_tokens
    dtype = embed(mx.array([0])).dtype
    n_train = sum(value.size for _, value in tree_flatten(bundle.trainable_parameters()))
    print(f"trainable parameters: {n_train / 1e6:.1f}M (LoRA + projector)", flush=True)
    e_bar, e_arrow = embed(mx.array(tok.encode("|"))), embed(mx.array(tok.encode(" ->")))
    frames_cache = {}

    def frames(key):
        if key not in frames_cache:
            frames_cache[key] = mx.array(np.load(FRAMES / f"{key}.npy").astype(np.float32))
        return frames_cache[key]

    def build(key, data):
        audio = proj(frames(key)).astype(dtype)
        chunks, labels = [embed(mx.array(tok.encode(data["scene"])))], []
        pos = chunks[0].shape[0]
        for _, _, first, end, answer in data["segments"]:
            ids = tok.encode(" " + answer + "\n")
            chunks += [e_bar, audio[first:end], e_arrow, embed(mx.array(ids))]
            pos += e_bar.shape[0] + end - first + e_arrow.shape[0]
            labels.append((pos - 1, ids))
            pos += len(ids)
        x = mx.concatenate(chunks)
        y, mask = np.zeros(x.shape[0], dtype=np.int32), np.zeros(x.shape[0], dtype=np.float32)
        for start, ids in labels:
            y[start:start + len(ids)], mask[start:start + len(ids)] = ids, 1
        return x, y, mask

    def loss_fn(current_bundle, batch):
        built = [build(key, data) for key, data in batch]
        length = max(x.shape[0] for x, _, _ in built)
        x = mx.stack([mx.pad(e, [(0, length - e.shape[0]), (0, 0)]) for e, _, _ in built])
        y = mx.array(np.stack([np.pad(t, (0, length - len(t))) for _, t, _ in built]))
        mask = mx.array(np.stack([np.pad(t, (0, length - len(t))) for _, _, t in built]))
        logits = current_bundle.model(mx.zeros(x.shape[:2], dtype=mx.int32), input_embeddings=x).astype(mx.float32)
        return (nn.losses.cross_entropy(logits, y) * mask).sum() / mask.sum()

    def stream(key, data):
        audio, predictions = proj(frames(key)).astype(dtype), []
        ctx = embed(mx.array(tok.encode(data["scene"])))
        for _, _, first, end, _ in data["segments"]:
            ctx = mx.concatenate([ctx, e_bar, audio[first:end], e_arrow])
            out = []
            for token, _ in generate_step(mx.array([], dtype=mx.uint32), model, input_embeddings=ctx, max_tokens=128):
                out.append(token.item() if hasattr(token, "item") else token)
                if "\n" in tok.decode(out[-1:]):
                    break
            text = tok.decode(out)
            line = text.split("\n")[0].strip() if "\n" in text else "<wait>"
            line = " ; ".join(edit.strip() for edit in line.split(" ; ") if edit.strip()) if line not in ("", "<wait>") else "<wait>"
            predictions.append(line)
            ctx = mx.concatenate([ctx, embed(mx.array(tok.encode(" " + line + "\n")))])
        return predictions

    def evaluate(label):
        losses = [loss_fn(bundle, valid[index:index + args.batch]).item() for index in range(0, len(valid), args.batch)]
        words = right = edits_gold = edits_pred = edits_hit = exact = 0
        sample = None
        cases = []
        tree_hit = tree_gold = tree_pred = tree_exact = tree_cases = 0
        general_hit = general_gold = general_pred = 0
        for key, data in valid:
            gold, pred = [segment[4] for segment in data["segments"]], stream(key, data)
            words += len(gold)
            right += sum(g == p for g, p in zip(gold, pred))
            exact += gold == pred
            hit, expected, actual = edit_counts(gold, pred)
            edits_hit, edits_gold, edits_pred = edits_hit + hit, edits_gold + expected, edits_pred + actual
            if sample is None and any(line != "<wait>" for line in gold):
                sample = [(segment[0], g, p) for segment, g, p in zip(data["segments"], gold, pred)]
            gold_ops, pred_ops = untimed_operations(gold), untimed_operations(pred)
            op_hits = sum((Counter(gold_ops) & Counter(pred_ops)).values())
            is_tree = data.get("is_tree_case", False)
            if is_tree:
                tree_cases += 1
                tree_hit += op_hits
                tree_gold += len(gold_ops)
                tree_pred += len(pred_ops)
                tree_exact += gold_ops == pred_ops
            else:
                general_hit += hit
                general_gold += expected
                general_pred += actual
            cases.append({"key": key, "is_tree_case": is_tree, "gold": gold, "pred": pred,
                          "acoustic_segments": [{"label": segment[0], "frame_start": segment[2] * 2,
                                                  "frame_end": segment[3] * 2} for segment in data["segments"]],
                          "gold_operations": gold_ops, "pred_operations": pred_ops,
                          "operation_f1_ignoring_word_timing": 2 * op_hits / max(len(gold_ops) + len(pred_ops), 1),
                          "complete_operation_sequence_exact": gold_ops == pred_ops})
        precision, recall = edits_hit / max(edits_pred, 1), edits_hit / max(edits_gold, 1)
        scores = {"val_loss": sum(losses) / len(losses), "word_acc": right / max(words, 1),
                  "edit_precision": precision, "edit_recall": recall,
                  "edit_f1": 2 * edits_hit / max(edits_gold + edits_pred, 1), "exact": exact / len(valid),
                  "edits_hit": edits_hit, "edits_gold": edits_gold, "edits_pred": edits_pred}
        if args.causal_boundaries_json:
            scores.update(tree_case_edit_f1=2 * tree_hit / max(tree_gold + tree_pred, 1),
                          tree_case_exact=tree_exact / max(tree_cases, 1), tree_case_count=tree_cases,
                          general_edit_f1=2 * general_hit / max(general_gold + general_pred, 1))
        if not all(math.isfinite(value) for value in scores.values()):
            raise ValueError("Non-finite DEV metric; refusing checkpoint selection")
        (out / f"dev-predictions-{label}.json").write_text(json.dumps(
            {"evaluation": label, "scores": scores, "valid_keys": [key for key, _ in valid], "cases": cases}, indent=2))
        return scores, sample

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = (out / "log.txt").open("w")
    wb = None
    steps = args.steps or math.ceil(args.epochs * len(train) / args.batch)
    if not args.no_wandb:
        import wandb
        wb = wandb.init(project="voice-cad", name=out.name, job_type="audio-build", dir=str(out),
                        config={**vars(args), "iters": steps, "learning_rate": args.lr, "batch_size": args.batch,
                                "num_layers": NUM_LAYERS, "adapter_path": str(out), "base_model": BASE_MODEL})

    def report(message):
        print(message, flush=True)
        log.write(message + "\n")
        log.flush()

    def fmt(scores):
        text = (f"valid loss {scores['val_loss']:.3f} | word acc {100 * scores['word_acc']:.0f}% | "
                f"edit precision {100 * scores['edit_precision']:.0f}% | edit recall {100 * scores['edit_recall']:.0f}% | "
                f"edit F1 {100 * scores['edit_f1']:.0f}% | exact {100 * scores['exact']:.0f}%")
        if args.causal_boundaries_json:
            text += (f" | tree operation F1 {100 * scores['tree_case_edit_f1']:.0f}%"
                     f" | tree exact {100 * scores['tree_case_exact']:.0f}%"
                     f" | general F1 {100 * scores['general_edit_f1']:.0f}%")
        return text

    def save():
        mx.save_safetensors(str(out / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
        proj.save_weights(str(out / "projector.safetensors"))
        (out / "adapter_config.json").write_text(json.dumps(
            {"fine_tune_type": "lora", "num_layers": NUM_LAYERS, "lora_parameters": LORA, "model": BASE_MODEL}, indent=2))

    started = time.time()
    baseline, _ = evaluate("step-0000")
    best, selected_step = baseline.copy(), 0
    history = [{"step": 0, **baseline}]
    save()
    report(f"baseline step 0: {fmt(baseline)} on the same {len(valid)} DEV examples (saved)")
    if wb:
        wb.log({"iteration": 0, **baseline}, step=0)
    warmup = min(100, max(1, steps // 10))
    schedule = optim.join_schedules([optim.linear_schedule(1e-7, args.lr, warmup),
                                     optim.cosine_decay(args.lr, max(steps - warmup, 1), args.lr / 10)], [warmup])
    opt = optim.AdamW(learning_rate=schedule, weight_decay=0.0)
    step_fn = nn.value_and_grad(bundle, loss_fn)
    rng, order, recent = random.Random(args.seed), [], []
    training_started = time.time()
    for step in range(1, steps + 1):
        while len(order) < args.batch:
            order += rng.sample(train, len(train))
        batch, order = order[:args.batch], order[args.batch:]
        loss, grads = step_fn(bundle, batch)
        opt.update(bundle, grads)
        mx.eval(bundle.trainable_parameters(), opt.state, loss)
        recent.append(loss.item())
        if step % 25 == 0:
            report(f"step {step}/{steps}  train loss {sum(recent) / len(recent):.3f}  {(time.time() - training_started) / step:.2f} s/step")
            if wb:
                wb.log({"iteration": step, "train_loss": sum(recent) / len(recent),
                        "iterations_per_second": step / (time.time() - training_started),
                        "peak_memory": mx.get_peak_memory() / 1e9}, step=step)
            recent = []
        if step % args.eval_every == 0 or step == steps:
            scores, _ = evaluate(f"step-{step:04d}")
            history.append({"step": step, **scores})
            tag = ""
            improved = better_causal_checkpoint(scores, best, baseline) if args.causal_boundaries_json else better_checkpoint(scores, best)
            if improved:
                best, selected_step = scores.copy(), step
                save()
                tag = " (saved)"
            report(f"  step {step}: {fmt(scores)} on the same {len(valid)} DEV examples{tag}")
            if wb:
                wb.log({"iteration": step, **scores}, step=step)

    model.load_weights(str(out / "adapters.safetensors"), strict=False)
    proj.load_weights(str(out / "projector.safetensors"))
    mx.eval(bundle.trainable_parameters())
    final, sample = evaluate("selected")
    report(f"selected step {selected_step}: {fmt(final)}")
    report("\nexample (word: gold | predicted):")
    for word, gold, pred in sample or []:
        report(f"  {word:>10}: {gold} | {pred}{'' if gold == pred else '   <-- differs'}")
    (out / "config.json").write_text(json.dumps(
        {**vars(args), "steps": steps, "selected_step": selected_step,
         "selection_metric": "tree_operation_f1_then_general_f1_then_loss_with_baseline_general_f1_floor" if args.causal_boundaries_json else "fixed_dev_edit_f1_then_loss", "best_valid_loss": best["val_loss"],
         "baseline": baseline, "selected": best, "final": final, "evaluation_history": history,
         "train_keys": [key for key, _ in train], "valid_keys": [key for key, _ in valid]}, indent=2))
    report(f"done in {(time.time() - started) / 60:.1f} min -> {out}")
    log.close()
    if wb:
        wb.summary.update({"selected_step": selected_step, "best_valid_loss": best["val_loss"],
                           **{f"final_{key}": value for key, value in final.items()}})
        wb.finish()


if __name__ == "__main__":
    main()
