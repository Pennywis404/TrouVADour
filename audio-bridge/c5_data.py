"""C5a, Stage 2 data: audio + <wait> / edits, word by word (option A: the model does not write the word).

Same streaming format as the text model, with each heard word replaced by its audio:
    <scene>\\n ... </scene>\\n
    | [projector vectors of the audio up to the end of word 1] -> <wait>\\n
    | [vectors up to the end of word 2]                         -> + tower: cylinder ...\\n
Word end times come from ElevenLabs' character timestamps. One vector = 2 encoder frames = 160 ms;
the segment of a word holds the vectors not given yet whose start is before the word's end.
(In real time the encoder needs 480 ms of look-ahead, so this decision happens ~0.5 s after the word.)

Usage (from the project root): .venv/bin/python audio-bridge/c5_data.py     # checks every example, prints 2
"""
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "data-gen"))
from make_streaming import heard_words, stream_lines  # noqa: E402

AUDIO = ROOT / "data/audio/eleven_v3"
FRAMES = ROOT / "data/audio/eleven_v3_frames"
VEC_SECONDS = 0.16  # 2 frames of 80 ms (projector STACK = 2)


def word_end_times(meta):
    """End time (s) of every heard word of the spoken text, from the character timestamps."""
    text, al = meta["text"], meta["alignment"]
    assert "".join(al["characters"]) == text, "alignment does not match the text"
    ends = al["character_end_times_seconds"]
    out = []
    for m in re.finditer(r"\S+", text):
        raw, low = m.group(), m.group().lower()
        pos = 0
        for w in heard_words(raw):  # "middle-ish," -> middle, ish: each gets the end of its own letters
            i = low.find(w, pos)
            if i < 0:
                raise ValueError(f"word {w!r} not found in {raw!r}")
            pos = i + len(w)
            out.append((w, ends[m.start() + pos - 1]))
    return out


def build(key, split_entry):
    """{scene, segments: [(word, end_s, v0, v1, answer)], n_vectors} for one example."""
    ex = split_entry["example"]
    meta = json.loads((AUDIO / f"{key}.json").read_text())
    timed = word_end_times(meta)
    lines = stream_lines(ex)
    if [w for w, _ in timed] != [w for w, _ in lines]:
        raise ValueError("heard words differ between the audio text and the stream")
    n_vec = int(np.load(FRAMES / f"{key}.npy", mmap_mode="r").shape[0]) // 2
    segments, v0 = [], 0
    for (word, end), (_, edits) in zip(timed, lines):
        v1 = min(max(v0, math.ceil(end / VEC_SECONDS)), n_vec)
        segments.append((word, end, v0, v1, " ; ".join(edits) if edits else "<wait>"))
        v0 = v1
    scene = "<scene>\n" + "".join(f"{l}\n" for l in ex["scene_before"] if isinstance(l, str)) + "</scene>\n"
    return {"scene": scene, "segments": segments, "n_vectors": n_vec}


def load_split(split):
    splits = json.loads((ROOT / "data/audio/splits.json").read_text())
    return [(k, build(k, v)) for k, v in splits.items() if v["split"] == split]


if __name__ == "__main__":
    splits = json.loads((ROOT / "data/audio/splits.json").read_text())
    stats = {"ok": 0, "errors": 0, "words": 0, "empty_segments": 0}
    shown = 0
    for key, v in splits.items():
        if v["split"] == "unused":
            continue
        try:
            d = build(key, v)
        except Exception as e:  # noqa: BLE001
            stats["errors"] += 1
            print(f"ERROR {key}: {e}")
            continue
        stats["ok"] += 1
        stats["words"] += len(d["segments"])
        stats["empty_segments"] += sum(1 for s in d["segments"] if s[3] == s[2])
        if shown < 2 and v["split"] == "train" and any(s[4] != "<wait>" for s in d["segments"]) and len(d["segments"]) < 14:
            shown += 1
            print(f"\n=== {key} ({v['split']}) | {d['n_vectors']} vectors | scene before:\n{d['scene']}", end="")
            for word, end, a, b, ans in d["segments"]:
                print(f"  {word:>10}  ends {end:5.2f} s  vectors [{a:2}:{b:2}] ({b - a})  -> {ans}")
    print(f"\n{stats}")
