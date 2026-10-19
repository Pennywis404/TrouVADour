"""Which split (train / valid / test) each generated audio belongs to.

The splits of data/train/20261018-x2-norm only exist as word-by-word stream text, so an
example is matched by its scene + heard-word sequence (the same normalization as training).
Audio of utterances that are in no split is marked "unused".

Usage (from the project root): .venv/bin/python audio-bridge/splits.py
Writes data/audio/splits.json  {audio key: {"split": ..., "words": [...], "example": {...}}}
"""
import hashlib
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data-gen"))
from make_streaming import stream_lines  # noqa: E402

SPLITS = ROOT / "data/train/20261018-x2-norm"
AUDIO = ROOT / "data/audio/eleven_v3"


def spoken(utterance):  # same as c2_generate.spoken
    text = re.sub(r"\s*‹[^›]*›\s*", " ", utterance)
    return re.sub(r"\s+", " ", re.sub(r"\s+([,.!?])", r"\1", text)).strip()


def signature_of_stream(text):
    scene = text.split("</scene>")[0]
    words = re.findall(r"^\| (\S+) ->", text, flags=re.M)
    return scene.strip(), tuple(words)


signatures = {}
for split in ["train", "valid", "test"]:
    for line in (SPLITS / f"{split}.jsonl").read_text().splitlines():
        signatures[signature_of_stream(json.loads(line)["text"])] = split

out = {}
for path in sorted((ROOT / "data/examples/runs").glob("*/valid.jsonl")):
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        ex = json.loads(line)
        key = hashlib.sha1(spoken(ex["utterance"]).encode()).hexdigest()[:16]
        scene = "<scene>\n" + "".join(f"{l}\n" for l in ex["scene_before"] if isinstance(l, str))
        sig = (scene.strip(), tuple(w for w, _ in stream_lines(ex)))
        split = signatures.get(sig, "unused")
        if key in out and out[key]["split"] != "unused" and split == "unused":
            continue  # same sentence twice (two runs): keep the one that is in a split
        out[key] = {"split": split, "has_audio": (AUDIO / f"{key}.json").exists(),
                    "words": list(sig[1]), "example": ex}

(ROOT / "data/audio/splits.json").write_text(json.dumps(out, ensure_ascii=False))
c = Counter((v["split"], v["has_audio"]) for v in out.values())
print("split, has audio -> count:", dict(sorted(c.items())))
print("split sizes expected:", {s: len((SPLITS / f'{s}.jsonl').read_text().splitlines()) for s in ['train', 'valid', 'test']})
