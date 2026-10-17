"""Turn validated examples into word-by-word streaming sequences for LoRA training.

One example becomes one text sequence (mlx-lm "text" format):

  <scene>
  + walls: box w=40 h=6 d=1.5
  </scene>
  | add -> <wait>
  | three -> <wait>
  | towers -> + tower: cylinder r=2 h=10 ; + towers: repeat of=tower n=3
  | at -> <wait>
  | the -> <wait>
  | corners -> towers.at=corners(walls) ; commit towers
  </stream>

At inference the caller writes "| <word> ->" and the model completes the line
(edits, or <wait>). Text replaces audio for now; the format stays the same
when audio frames take the place of the words.

Usage (from data-gen/):
  python3 make_streaming.py ../data/examples/runs/<run>/valid.jsonl --test 150 --valid 50
Writes ../data/train/<run>/{train,valid,test}.jsonl   (test = never trained on)
"""
import argparse
import json
import random
import re
from pathlib import Path

MARKER = re.compile(r"‹(\d+|commit)›")


def heard_words(word):
    """A written word as a speech recognizer outputs it: lowercase letters and apostrophes,
    no punctuation (the streaming FastConformer can only write a-z, ' and space).
    "Now," -> ["now"]; "middle-ish," -> ["middle", "ish"]; "," -> []."""
    return [w.strip("'") for w in re.sub(r"[^a-z']+", " ", word.lower()).split() if w.strip("'")]


def stream_lines(ex):
    """[(word, [edit lines emitted right after it])] for one example.
    Words are normalized by heard_words; edits of a word that vanishes (a bare ",")
    stay on the previous word."""
    out, pending = [], None
    for part in re.split(r"(‹(?:\d+|commit)›)", ex["utterance"]):
        m = MARKER.fullmatch(part)
        if m:
            key = m[1]
            line = "commit " + ", ".join(ex["commit"]) if key == "commit" else ex["edits"][key]
            if out:
                out[-1][1].append(line)
            else:  # marker before any word: attach to the first word
                pending = (pending or []) + [line]
            continue
        for word in (w for raw in part.split() for w in heard_words(raw)):
            out.append((word, pending or []))
            pending = None
    return out


def to_text(ex):
    lines = ["<scene>", *ex["scene_before"], "</scene>"]
    for word, edits in stream_lines(ex):
        lines.append(f"| {word} -> {' ; '.join(edits) if edits else '<wait>'}")
    lines.append("</stream>")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("valid_jsonl", nargs="+")
    ap.add_argument("--test", type=int, default=150)
    ap.add_argument("--valid", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--name", default=None, help="output folder name (default: the run folder name)")
    args = ap.parse_args()

    examples = [json.loads(l) for p in args.valid_jsonl for l in Path(p).read_text().splitlines() if l.strip()]
    random.Random(args.seed).shuffle(examples)
    # Each example comes from its own seed, so splitting by example keeps test sentences unseen.
    test, valid, train = (examples[:args.test], examples[args.test:args.test + args.valid],
                          examples[args.test + args.valid:])
    name = args.name or Path(args.valid_jsonl[0]).parent.name
    out = Path(__file__).resolve().parent.parent / "data" / "train" / name
    out.mkdir(parents=True, exist_ok=True)
    for split, rows in (("train", train), ("valid", valid), ("test", test)):
        with (out / f"{split}.jsonl").open("w") as f:
            for ex in rows:
                f.write(json.dumps({"text": to_text(ex)}, ensure_ascii=False) + "\n")
        # keep the source examples of the test split for evaluation
        if split == "test":
            with (out / "test_examples.jsonl").open("w") as f:
                for ex in rows:
                    f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    words = sum(len(stream_lines(ex)) for ex in examples)
    acts = sum(1 for ex in examples for _, e in stream_lines(ex) if e)
    print(f"{len(examples)} examples -> train {len(train)} · valid {len(valid)} · test {len(test)}  ({out})")
    print(f"{words} words, {acts} with edits ({100 * acts / max(words, 1):.0f}%), the rest <wait>")
    print("\nexample:\n" + to_text(train[0] if train else examples[0]))


if __name__ == "__main__":
    main()
