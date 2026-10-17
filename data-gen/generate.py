"""Generate training examples with Claude as the teacher, from the Minecraft seeds.

Each batch = 20 seeds (mixed phenomena) + one random set of knobs (persona,
scene type, ...). The teacher transposes every seed into one example in edit
language v0.3; each example is validated with validate.py.

Usage (from data-gen/, with the project's uv environment):
  uv run python generate.py --batches 5 --dry-run   # print the first request, no API call
  uv run python generate.py --batches 5             # 5 calls x 20 seeds = 100 examples

Credentials: the Anthropic SDK default chain (ANTHROPIC_API_KEY, or the active
`ant auth login` profile). An ANTHROPIC_API_KEY in data-gen/.env (never
committed) takes precedence. Optional in .env: TEACHER_MODEL (default
claude-opus-5-5), TEACHER_EFFORT (low|medium|high|xhigh|max, default medium).

Writes data/examples/runs/<run>/raw/batch_XX.json  (request, raw answer, usage)
       data/examples/runs/<run>/valid.jsonl, rejected.jsonl
"""
import argparse
import json
import os
import random
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import anthropic

from validate import validate

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
SEEDS = DATA / "seeds" / "minecraft_msdc.jsonl"
SYSTEM = HERE / "prompts" / "system_v0.3.1.txt"
OUT = DATA / "examples"
SPEC = "v0.3.1"
BATCH_SIZE = 20
MAX_TOKENS = 32000  # 20 short examples + thinking; streamed, so no HTTP timeout

# $ per million tokens, Claude Opus 5.5 (cache write = 1.25x input, 5-minute TTL).
PRICES = {"in": 4.0, "cache_write": 5.0, "cache_read": 0.20, "out": 20.0}

PHENOMENA = ["remove", "mirror", "recency", "copy", "correction", "number", "anaphora", "position", "build_verb"]
KNOBS = {
    "persona": [
        "a ten-year-old kid, excited, short sentences",
        "a retired carpenter who speaks slowly and precisely",
        "an architect in a hurry",
        "a gamer who talks like on a Discord call",
        "a grandmother who is new to computers, polite and a bit hesitant",
        "a teenager, casual, uses 'like' a lot",
        "a landscape gardener",
        "a stage designer for a theatre",
        "a non-native English speaker, simple words",
        "a tired parent building a scene with their child",
        "a real estate agent describing a dream house",
        "a teacher explaining to a class",
    ],
    "scene_type": ["house", "medieval castle", "garden", "small town", "interior room", "park",
                   "farm", "playground", "harbour", "space base"],
    "scene_before": ["empty", "a few objects (write 1-3 lines)", "a busy scene (write 4-8 lines)"],
    "style": ["casual", "precise", "hesitant"],
    "disfluency": ["none", "filler uh/um", "restart", "correction on a number",
                   "correction on color or position", "keep the seed's own disfluency"],
    "complexity": [[1, 2], [1, 3], [2, 4]],
}


def load_env():
    """Read data-gen/.env into the environment (does not override what is already set)."""
    path = HERE / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                key, val = line.split("=", 1)
                val = val.strip().strip('"').strip("'")
                if val:  # an empty key would block the ant profile fallback
                    os.environ.setdefault(key.strip(), val)


def pick_seeds(rng, n_batches):
    """n_batches x 20 seeds from the train split, round-robin over phenomena, no repeats."""
    seeds = [json.loads(line) for line in SEEDS.open()]
    seeds = [s for s in seeds if s["split"] == "train" and 4 <= len(s["text"].split()) <= 25]
    pools = {tag: [s for s in seeds if tag in s["phenomena"]] for tag in PHENOMENA}
    for pool in pools.values():
        rng.shuffle(pool)
    used, batches = set(), []
    for _ in range(n_batches):
        batch = []
        while len(batch) < BATCH_SIZE:
            for tag in PHENOMENA:
                while pools[tag] and pools[tag][-1]["id"] in used:
                    pools[tag].pop()
                if pools[tag] and len(batch) < BATCH_SIZE:
                    seed = pools[tag].pop()
                    used.add(seed["id"])
                    batch.append(seed)
        batches.append(batch)
    return batches


def user_message(knobs, seeds):
    lines = [f"Generate {len(seeds)} examples, one per seed, in this order."]
    for key in ("persona", "scene_type", "scene_before", "style", "disfluency"):
        lines.append(f"{key}: {knobs[key]}")
    lo, hi = knobs["complexity"]
    lines.append(f"complexity: {lo}-{hi} edits per utterance")
    lines.append("\nSEEDS")
    for s in seeds:
        context = " / ".join(s["context"]) or "(none)"
        lines.append(f'- seed_id: {s["id"]}\n  context: {context}\n  seed: {s["text"]}')
    return "\n".join(lines)


def call_teacher(client, model, effort, system, user):
    # The system prompt is identical for every batch: cached after the first call.
    # Thinking is always on for Opus 5.5; effort is the only control.
    with client.messages.stream(
        model=model,
        max_tokens=MAX_TOKENS,
        system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort},
    ) as stream:
        return stream.get_final_message()


def parse_examples(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip())
    data = json.loads(text)
    return data if isinstance(data, list) else data.get("examples", [])


def cost(usage):
    return (usage["input_tokens"] * PRICES["in"]
            + (usage.get("cache_creation_input_tokens") or 0) * PRICES["cache_write"]
            + (usage.get("cache_read_input_tokens") or 0) * PRICES["cache_read"]
            + usage["output_tokens"] * PRICES["out"]) / 1e6  # output includes thinking


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="batches sent to the API at the same time")
    ap.add_argument("--run", default=None, help="resume this run folder (keeps its batches)")
    ap.add_argument("--skip", type=int, default=0, help="skip the first N batches (already done)")
    ap.add_argument("--rebuild", action="store_true",
                    help="rebuild valid/rejected.jsonl of --run from its raw answers (no API call)")
    args = ap.parse_args()

    load_env()
    model = os.environ.get("TEACHER_MODEL", "claude-opus-5-5")
    effort = os.environ.get("TEACHER_EFFORT", "medium")
    rng = random.Random(args.seed)
    system = SYSTEM.read_text()
    batches = pick_seeds(rng, args.batches)
    knobs = [{k: rng.choice(v) for k, v in KNOBS.items()} for _ in batches]

    if args.dry_run:
        print(f"teacher: {model}, effort {effort}")
        print(f"system prompt: {len(system)} chars, ~{len(system) // 4} tokens (cached after the first call)")
        print(f"{len(batches)} batches x {BATCH_SIZE} seeds\n\n=== batch 1 user message ===")
        print(user_message(knobs[0], batches[0]))
        return

    client = anthropic.Anthropic()
    run = args.run or time.strftime("%Y%m%d-%H%M%S")
    run_dir = OUT / "runs" / run
    raw_dir = run_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    totals = {"returned": 0, "valid": 0, "rejected": 0, "cost": 0.0, "out_tokens": 0, "cache_read": 0}

    def ask(i, seeds, kn):
        """One API call (runs in a worker thread); saves the raw answer."""
        user = user_message(kn, seeds)
        msg = call_teacher(client, model, effort, system, user)
        usage = msg.to_dict()["usage"]
        text = "".join(b.text for b in msg.content if b.type == "text")
        (raw_dir / f"batch_{i:02d}.json").write_text(json.dumps(
            {"knobs": kn, "seed_ids": [s["id"] for s in seeds], "user": user, "answer": text,
             "stop_reason": msg.stop_reason, "usage": usage, "message_id": msg.id},
            ensure_ascii=False, indent=1))
        return msg, usage, text

    class Saved:  # a raw answer read back from disk, shaped like the bits of a Message we use
        def __init__(self, raw):
            self.stop_reason, self.stop_details = raw.get("stop_reason"), None

    if args.rebuild:
        for name in ("valid.jsonl", "rejected.jsonl"):
            (run_dir / name).unlink(missing_ok=True)
        results = []
        for i, (seeds, kn) in enumerate(zip(batches, knobs), 1):
            f = raw_dir / f"batch_{i:02d}.json"
            if f.exists():
                raw = json.loads(f.read_text())
                results.append(((i, seeds, kn), (Saved(raw), raw["usage"], raw["answer"])))
        print(f"rebuilding from {len(results)} raw batches")
    else:
        jobs = [(i, seeds, kn) for i, (seeds, kn) in enumerate(zip(batches, knobs), 1)
                if i > args.skip and not (raw_dir / f"batch_{i:02d}.json").exists()]
        print(f"{len(jobs)} batches to request")
        pool = ThreadPoolExecutor(max_workers=args.workers)
        futures = {pool.submit(ask, *job): job for job in jobs}

        def gather():
            for fut in as_completed(futures):
                try:
                    yield futures[fut], fut.result()
                except Exception as e:  # any failure (API, network, ...) skips that batch only
                    yield futures[fut], e
        results = gather()

    for (i, seeds, kn), res in results:  # validate and write in the main thread, one batch at a time
        if isinstance(res, Exception):
            print(f"batch {i}: failed ({type(res).__name__}: {res}); skipped, rerun to fill it", flush=True)
            continue
        msg, usage, text = res
        examples = []
        if msg.stop_reason == "refusal":
            print(f"batch {i}: refused ({msg.stop_details}); saved raw, skipped")
        else:
            if msg.stop_reason == "max_tokens":
                print(f"batch {i}: hit max_tokens, answer may be cut")
            try:
                examples = parse_examples(text)
            except (json.JSONDecodeError, AttributeError) as e:
                print(f"batch {i}: answer is not a JSON array ({e}); saved raw, skipped")

        seed_text = {s["id"]: s["text"] for s in seeds}
        req = {"scene_type": kn["scene_type"], "disfluency": kn["disfluency"], "complexity": kn["complexity"]}
        valid = rejected = 0
        with (run_dir / "valid.jsonl").open("a") as fv, (run_dir / "rejected.jsonl").open("a") as fr:
            for ex in examples:
                errors, warnings = validate(ex, req)
                ex["seed_text"] = seed_text.get(ex.get("seed_id"), "")
                ex["meta"] = {"run": run, "batch": i, "teacher": model, "effort": effort, "spec": SPEC,
                              "knobs": kn, "warnings": warnings}
                if errors:
                    ex["errors"] = errors
                    fr.write(json.dumps(ex, ensure_ascii=False) + "\n")
                    rejected += 1
                else:
                    fv.write(json.dumps(ex, ensure_ascii=False) + "\n")
                    valid += 1

        c = cost(usage)
        totals["returned"] += len(examples)
        totals["valid"] += valid
        totals["rejected"] += rejected
        totals["cost"] += c
        totals["out_tokens"] += usage["output_tokens"]
        totals["cache_read"] += usage.get("cache_read_input_tokens") or 0
        print(f"batch {i}: {len(examples)} returned, {valid} valid, {rejected} rejected | "
              f"out {usage['output_tokens']} tok, cache read {usage.get('cache_read_input_tokens') or 0} | "
              f"${c:.3f} | {kn['scene_type']}, {kn['disfluency']}", flush=True)

    t = totals
    print(f"\nTOTAL: {t['returned']} returned, {t['valid']} valid ({100 * t['valid'] / max(t['returned'], 1):.0f}%), "
          f"{t['rejected']} rejected | ${t['cost']:.2f}")
    if t["valid"]:
        print(f"output tokens per valid example: {t['out_tokens'] / t['valid']:.0f} (thinking included)")
        print(f"extrapolated cost for 10,000 valid examples: ${t['cost'] / t['valid'] * 10_000:.0f} "
              f"(Batch API would halve it)")
    if t["cache_read"] == 0 and len(batches) > 1:
        print("note: no cache reads - the system prompt was not cached")
    print(f"run folder: {run_dir}")


if __name__ == "__main__":
    main()
