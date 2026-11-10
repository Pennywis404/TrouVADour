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
from numbers import Integral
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


def validate_boundary_entry(key, split_entry, entry, n_frames):
    """Validate offline TRAIN/VALID partitions against the original split entry."""
    if split_entry["split"] not in ("train", "valid"):
        raise ValueError("Boundary adaptation accepts only original TRAIN/VALID examples")
    if entry.get("key") != key or entry.get("split") != split_entry["split"]:
        raise ValueError(f"Boundary key/split does not match the original split: {key}")
    if (isinstance(n_frames, bool) or not isinstance(n_frames, Integral) or n_frames < 0
            or isinstance(entry.get("n_frames"), bool) or not isinstance(entry.get("n_frames"), Integral)
            or entry.get("n_frames") != n_frames):
        raise ValueError(f"Boundary frame count does not match cached features: {key}")
    words = entry.get("words")
    if (not isinstance(words, list) or not all(isinstance(word, dict) for word in words)
            or [word.get("word") for word in words] != split_entry["words"]):
        raise ValueError(f"Boundary words do not exactly match the original words: {key}")
    cursor, available = 0, n_frames // 2 * 2
    for index, word in enumerate(words):
        start, end = word.get("selected_frame_start"), word.get("selected_frame_end")
        if any(isinstance(value, bool) or not isinstance(value, Integral) for value in (start, end)):
            raise ValueError(f"Boundary offsets must be integer encoder frames: {key}/{index}")
        if start % 2 or end % 2 or start != cursor or not start <= end <= available:
            raise ValueError(f"Boundary frames must be even, contiguous and within available pairs: {key}/{index}")
        if "index" in word and word["index"] != index:
            raise ValueError(f"Boundary word index is inconsistent: {key}/{index}")
        cursor = end
    return entry


def load_boundary_manifest(path, splits=None):
    """Read only an explicit TRAIN/VALID subset; never trust replacement labels."""
    if splits is None:
        splits = json.loads((ROOT / "data/audio/splits.json").read_text())
    payload = json.loads(Path(path).read_text())
    if (not isinstance(payload, dict) or isinstance(payload.get("schema_version"), bool)
            or not isinstance(payload.get("schema_version"), Integral)
            or payload.get("schema_version") != 1 or payload.get("frame_s") != 0.08
            or isinstance(payload.get("stack"), bool) or not isinstance(payload.get("stack"), Integral)
            or payload.get("stack") != 2
            or not isinstance(payload.get("examples"), list)):
        raise ValueError("Expected a version-1 paired boundary manifest on the 80ms/stack-2 grid")
    entries = {}
    for entry in payload["examples"]:
        if not isinstance(entry, dict) or not isinstance(entry.get("key"), str):
            raise ValueError("Boundary manifest entries require an audio key")
        key = entry["key"]
        if key in entries or key not in splits:
            raise ValueError(f"Duplicate or unknown boundary manifest key: {key}")
        # This check precedes opening any feature file or source example.
        if splits[key]["split"] not in ("train", "valid"):
            raise ValueError(f"TEST/unused keys are forbidden in an adaptation manifest: {key}")
        shape = np.load(FRAMES / f"{key}.npy", mmap_mode="r", allow_pickle=False).shape
        if len(shape) != 2 or shape[1] != 512:
            raise ValueError(f"Expected cached features with shape (T, 512): {key}")
        entries[key] = validate_boundary_entry(key, splits[key], entry, int(shape[0]))
    if not entries:
        raise ValueError("Boundary manifest contains no TRAIN/VALID examples")
    return entries


def build(key, split_entry, boundary_entry=None):
    """{scene, segments: [(word, end_s, v0, v1, answer)], n_vectors} for one example."""
    if boundary_entry is not None and split_entry["split"] not in ("train", "valid"):
        raise ValueError("Boundary adaptation accepts only original TRAIN/VALID examples")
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
    if boundary_entry is not None:
        # Only the acoustic partitions change. Teacher targets, scene and word
        # timestamps continue to come from the original source data.
        n_frames = int(np.load(FRAMES / f"{key}.npy", mmap_mode="r").shape[0])
        validate_boundary_entry(key, split_entry, boundary_entry, n_frames)
        if [word["word"] for word in boundary_entry["words"]] != [segment[0] for segment in segments]:
            raise ValueError(f"Boundary words do not match source teacher words: {key}")
        segments = [(word, end, replacement["selected_frame_start"] // 2,
                     replacement["selected_frame_end"] // 2, answer)
                    for (word, end, _, _, answer), replacement in zip(segments, boundary_entry["words"])]
    return {"scene": scene, "segments": segments, "n_vectors": n_vec}


def load_split(split, boundaries_json=None):
    splits = json.loads((ROOT / "data/audio/splits.json").read_text())
    if boundaries_json is None:
        return [(k, build(k, v)) for k, v in splits.items() if v["split"] == split]
    if split not in ("train", "valid"):
        raise ValueError("Boundary manifests may load only TRAIN or VALID")
    boundaries = load_boundary_manifest(boundaries_json, splits)
    return [(key, build(key, splits[key], entry)) for key, entry in boundaries.items()
            if splits[key]["split"] == split]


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
