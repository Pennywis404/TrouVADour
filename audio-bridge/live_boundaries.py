"""CTC boundary bookkeeping. Words label boundaries; the model receives acoustic frames."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class WordSegment:
    index: int
    word: str
    audio_end_s: float
    frame_start: int
    frame_end: int


def plan_segments(words, sent_words, sent_frames, available_frames, *, final=False, frame_s=0.08):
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
        requested = max(cursor, math.ceil(exclusive_end / 2) * 2)
        if requested > available and not final:
            break  # wait for the second frame of the projector pair
        boundary = min(available, requested)
        segments.append(WordSegment(index, str(entry["word"]), exclusive_end * frame_s, cursor, boundary))
        cursor = boundary
    return segments
