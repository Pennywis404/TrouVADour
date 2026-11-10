"""Offline causal retiming of trusted scene edits onto observed acoustic cuts.

Manifest: version 1, frame_s=.08, stack=2, optional runtime `policy` fields,
optional tree_repeat (1..20), and examples [{key, split, n_frames, words}].
Words contain CTC word/start_offset/end_offset, or explicit even
selected_frame_start/selected_frame_end cuts. Recognized text labels boundaries
only: the trainer embeds acoustic slices and trusted answers, never these words.
"""
import json
from numbers import Integral
from pathlib import Path
import re

import numpy as np

from boundary_calibration import BoundaryPolicy, corrected_end_s, projector_frame_end
from c5_data import FRAMES, ROOT, build as trusted_build

MAX_TAIL_FRAMES = 32
TREE_CREATE = re.compile(r"^\+\s+[^:]+:\s+tree\b")


def is_tree_example(source):
    return any(TREE_CREATE.match(edit.strip()) for segment in source["segments"]
               for edit in segment[4].split(" ; "))


def source_family(entry):
    return entry["example"]["seed_id"].rsplit("-", 1)[0]


def retime(source, words, n_frames, policy=None, max_tail_frames=MAX_TAIL_FRAMES):
    """Move each operation to the earliest cut that has heard its source audio."""
    if isinstance(n_frames, bool) or not isinstance(n_frames, Integral) or n_frames < 1:
        raise ValueError("A positive integer cached frame count is required")
    if (isinstance(max_tail_frames, bool) or not isinstance(max_tail_frames, Integral)
            or max_tail_frames < 2 or max_tail_frames % 2):
        raise ValueError("Final tail budget must be a positive even frame count")
    available = n_frames // 2 * 2
    if source["n_vectors"] * 2 != available:
        raise ValueError("Trusted source and observed cached feature lengths differ")
    policy = policy or BoundaryPolicy()
    segments, cursor = [], 0
    for index, word in enumerate(words):
        if not isinstance(word, dict) or not isinstance(word.get("word"), str):
            raise ValueError("Observed CTC entries require a boundary label")
        if "selected_frame_end" in word:
            end = word["selected_frame_end"]
            first = word.get("selected_frame_start", cursor)
            if any(isinstance(value, bool) or not isinstance(value, Integral) for value in (first, end)):
                raise ValueError("Explicit observed cuts must use integer frames")
            if first != cursor:
                raise ValueError("Explicit observed cuts must be contiguous")
        else:
            end = projector_frame_end(corrected_end_s(word, index, index == len(words) - 1, policy))
            end = min(available, max(cursor, end))
        if end % 2 or not cursor <= end <= available:
            raise ValueError("Observed cuts must be even, nondecreasing and within available pairs")
        segments.append([word["word"], end * .08, cursor // 2, end // 2, []])
        cursor = end
    # This EOF-only cut depends on available audio and a fixed budget, never a
    # teacher timestamp. Runtime must implement the same final-tail convention.
    if cursor < available:
        end = min(available, cursor + max_tail_frames)
        segments.append(["<final>", end * .08, cursor // 2, end // 2, []])
    if not segments:
        raise ValueError("No usable observed or final-tail acoustic segment")
    events = [(segment[3] * 2, operation.strip()) for segment in source["segments"]
              if segment[4] not in ("", "<wait>") for operation in segment[4].split(" ; ") if operation.strip()]
    event_index = 0
    for segment in segments:
        while event_index < len(events) and events[event_index][0] <= segment[3] * 2:
            segment[4].append(events[event_index][1])
            event_index += 1
    if event_index != len(events):
        raise ValueError("Final tail budget cannot make every trusted action available; no actions were discarded")
    return {"scene": source["scene"], "n_vectors": source["n_vectors"],
            "is_tree_case": is_tree_example(source),
            "segments": [tuple(segment[:4] + [" ; ".join(segment[4]) or "<wait>"]) for segment in segments]}


def load_split(split, manifest_path):
    if split not in ("train", "valid"):
        raise ValueError("Causal adaptation accepts only original TRAIN/VALID")
    payload = json.loads(Path(manifest_path).read_text())
    if (not isinstance(payload, dict) or payload.get("schema_version") != 1
            or payload.get("frame_s") != .08 or payload.get("stack") != 2
            or not isinstance(payload.get("examples"), list)):
        raise ValueError("Expected version-1 causal CTC manifest on the 80ms/stack-2 grid")
    policy_fields = payload.get("policy")
    policy = BoundaryPolicy(**{key: policy_fields[key] for key in
                            ("schema_version", "frame_s", "stack", "candidate", "coefficients")}) if policy_fields else BoundaryPolicy()
    repeat = payload.get("tree_repeat", 1)
    if isinstance(repeat, bool) or not isinstance(repeat, Integral) or not 1 <= repeat <= 20:
        raise ValueError("tree_repeat must be an integer from 1 through 20")
    original = json.loads((ROOT / "data/audio/splits.json").read_text())
    entries, families = {}, {"train": set(), "valid": set()}
    for entry in payload["examples"]:
        key = entry.get("key")
        if key in entries or key not in original:
            raise ValueError("Duplicate or unknown causal manifest key")
        if original[key]["split"] not in ("train", "valid") or entry.get("split") != original[key]["split"]:
            raise ValueError("Causal manifests must retain original TRAIN/VALID membership; TEST is forbidden")
        entries[key] = entry
        families[entry["split"]].add(source_family(original[key]))
    if families["train"] & families["valid"]:
        raise ValueError("Causal TRAIN/VALID source families must be disjoint")
    if policy_fields is None and any("selected_frame_end" not in word for entry in entries.values()
                                    for word in entry.get("words", [])):
        raise ValueError("Causal CTC-offset manifests require an explicit runtime policy; no implicit raw-policy fallback")
    rows = []
    for key, entry in entries.items():
        if entry["split"] != split:
            continue
        shape = np.load(FRAMES / f"{key}.npy", mmap_mode="r", allow_pickle=False).shape
        if len(shape) != 2 or shape[1] != 512 or entry.get("n_frames") != shape[0]:
            raise ValueError("Observed frame count must match original cached features")
        source = trusted_build(key, original[key])
        data = retime(source, entry["words"], int(shape[0]), policy,
                      payload.get("max_tail_frames", MAX_TAIL_FRAMES))
        rows.extend([(key, data)] * (repeat if split == "train" and is_tree_example(source) else 1))
    if not rows:
        raise ValueError(f"No {split.upper()} examples in causal manifest")
    return rows
