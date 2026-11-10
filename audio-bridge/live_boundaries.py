"""CTC boundary bookkeeping. Words label boundaries; the model receives acoustic frames."""
from dataclasses import dataclass
import math
from numbers import Integral
from boundary_calibration import corrected_end_s, projector_frame_end


@dataclass(frozen=True)
class WordSegment:
    index: int
    word: str
    audio_end_s: float
    frame_start: int
    frame_end: int


def plan_audio_tail(sent_frames, available_frames, *, max_frames=32):
    """One bounded, non-overlapping continuation after the input is known to end."""
    for name, value in (("sent_frames", sent_frames), ("available_frames", available_frames),
                        ("max_frames", max_frames)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    end = available_frames // 2 * 2
    if sent_frames % 2 or sent_frames > end:
        raise ValueError("Tail cursor must be even and within available frame pairs")
    if end - sent_frames > max_frames:
        raise ValueError("Unconsumed audio exceeds the bounded tail budget")
    return (sent_frames, end) if end > sent_frames else None


def plan_segments(words, sent_words, sent_frames, available_frames, *, final=False, frame_s=0.08, policy=None):
    """Partition frames using NeMo CTC last-token spikes on the 160 ms grid.

    The unfinished last CTC word waits for a successor, a pause, or EOF. Two
    words may intentionally receive the same vector boundary, as in training.
    NeMo end_offset is the zero-based last token emission index (inclusive),
    not an exclusive slice end. Include that frame before rounding to pairs.
    audio_end_s is the estimated end of that spike's 80 ms frame, not a gold
    acoustic word-end timestamp or a calibrated alignment.
    """
    limit = len(words) if final else max(0, len(words) - 1)
    available = available_frames // 2 * 2
    cursor = sent_frames
    segments = []
    for index in range(sent_words, limit):
        entry = words[index]
        end = float(entry["end_offset"])
        if not math.isfinite(end) or end < 0:
            raise ValueError("CTC word end must be a finite, nonnegative frame offset")
        exclusive_end = end + 1
        estimated_end_s = (exclusive_end * frame_s if policy is None else
                           corrected_end_s(entry, index, final and index == len(words) - 1, policy))
        requested = max(cursor, math.ceil(exclusive_end / 2) * 2 if policy is None else
                        projector_frame_end(estimated_end_s, frame_s))
        if requested > available and not final:
            break  # wait for the second frame of the projector pair
        boundary = min(available, requested)
        segments.append(WordSegment(index, str(entry["word"]), estimated_end_s, cursor, boundary))
        cursor = boundary
    return segments
