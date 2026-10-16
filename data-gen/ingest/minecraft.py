"""Ingest the Minecraft Structured Dialogue Corpus into the common seed format.

Source: https://huggingface.co/datasets/linagora/MinecraftStructuredDialogueCorpus
(CC0-1.0 per the dataset card). Only Architect turns are kept: they are the
human building instructions. Builder turns and chit-chat are dropped.

Usage: python3 ingest/minecraft.py      (from data-gen/)
Writes: ../data/raw/minecraft_msdc/*.json   (downloaded once)
        ../data/seeds/minecraft_msdc.jsonl  (one seed per line)

Seed format (shared by every source):
  id, source, license, split, kind, text, context (previous instructions of the
  same dialogue, for "that" / "it"), phenomena (tags), meta (source details)
"""
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path

SOURCE = "minecraft_msdc"
LICENSE = "CC0-1.0"
URL = "https://huggingface.co/datasets/linagora/MinecraftStructuredDialogueCorpus/resolve/main/{}"
FILES = {"train": "TRAIN_307.json", "val": "VAL_100.json", "test": "TEST_101.json", "dev": "DEV_32.json"}
CONTEXT = 3  # previous instructions kept as context

ROOT = Path(__file__).resolve().parents[2] / "data"
RAW = ROOT / "raw" / SOURCE
OUT = ROOT / "seeds" / f"{SOURCE}.jsonl"

NUMBER_WORDS = r"one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|half|single|double"
PHENOMENA = {
    "build_verb": r"\b(place|put|build|make|add|stack|extend|fill|create|start)\b",
    "remove": r"\b(remove|delete|take (it|that|them) (off|out|away)|get rid|break|destroy)\b",
    "position": r"\b(left|right|top|bottom|above|below|under|over|next to|beside|between|middle|center|centre|corner|edge|side|behind|front|end|across|diagonal)\b",
    "number": rf"\b(\d+|{NUMBER_WORDS})\b",
    "anaphora": r"\b(it|that|those|them|this|these|there)\b",
    "copy": r"\b(another|one more|same|again|replicate|copy|repeat|similar)\b",
    "mirror": r"\b(other side|opposite|mirror|symmetr\w*|reflect)\b",
    "recency": r"\b(just placed|you just|last one|previous|latest)\b",
    "correction": r"\b(no|sorry|actually|i mean|instead|wait|oops|undo)\b",
    "color": r"\b(red|orange|yellow|green|blue|purple)\b",
}
TAGS = {name: re.compile(p) for name, p in PHENOMENA.items()}
# An instruction mentions something to build or where; the rest is chit-chat ("ok", "great").
CONTENT = ("build_verb", "remove", "position", "number", "color", "copy", "mirror")


def download():
    RAW.mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        path = RAW / name
        if not path.exists():
            print(f"downloading {name}")
            urllib.request.urlretrieve(URL.format(name), path)


def tags(text):
    low = text.lower()
    return [name for name, rx in TAGS.items() if rx.search(low)]


def main():
    download()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    stats, phen, dropped = Counter(), Counter(), Counter()
    with OUT.open("w") as out:
        for split, name in FILES.items():
            for dialogue in json.load(open(RAW / name)):
                history = []
                for i, edu in enumerate(dialogue["edus"]):
                    if edu["speaker"] != "Architect":
                        continue
                    text = " ".join(edu["text"].split())
                    found = tags(text)
                    if not any(t in CONTENT for t in found):
                        dropped[text.lower()] += 1
                        continue
                    seed = {
                        "id": f"{SOURCE}-{dialogue['id']}-{i:03d}",
                        "source": SOURCE,
                        "license": LICENSE,
                        "split": split,
                        "kind": "instruction",
                        "text": text,
                        "context": history[-CONTEXT:],
                        "phenomena": found,
                        "meta": {"dialogue_id": dialogue["id"], "edu_index": i},
                    }
                    out.write(json.dumps(seed, ensure_ascii=False) + "\n")
                    history.append(text)
                    stats[split] += 1
                    phen.update(found)

    total = sum(stats.values())
    print(f"\nwrote {total} seeds to {OUT}")
    print("per split:", dict(stats))
    print(f"dropped (chit-chat): {sum(dropped.values())}, most common: {dropped.most_common(8)}")
    print("phenomena:", dict(phen.most_common()))


if __name__ == "__main__":
    main()
