"""Pure runtime timing policy fitted elsewhere on training/development audio.

Only CTC offsets, the committed word index, and known utterance-final status are
inputs. The policy never consumes transcript text or reference alignments.
"""
from dataclasses import dataclass
import json
import math
from numbers import Integral, Real
from pathlib import Path


FRAME_SECONDS = 0.08
STACK = 2
MAX_CORRECTION_SECONDS = 0.8


def projector_frame_end(end_s, frame_s=FRAME_SECONDS):
    """Round to an exclusive pair boundary, stable at floating-point grid ties."""
    end_s = _finite_number(end_s, "end_s")
    frame_s = _finite_number(frame_s, "frame_s")
    if frame_s <= 0:
        raise ValueError("frame_s must be positive")
    return max(0, STACK * math.ceil(end_s / (STACK * frame_s) - 1e-9))


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


@dataclass(frozen=True)
class BoundaryPolicy:
    coefficients: tuple = (0.0, 0.0, 0.0, 0.0)
    candidate: str = "raw"
    schema_version: int = 1
    frame_s: float = FRAME_SECONDS
    stack: int = STACK

    def __post_init__(self):
        if (isinstance(self.schema_version, bool) or not isinstance(self.schema_version, Integral)
                or self.schema_version != 1):
            raise ValueError("unsupported boundary policy schema_version")
        if isinstance(self.stack, bool) or not isinstance(self.stack, Integral) or self.stack != STACK:
            raise ValueError("boundary policy requires stack=2")
        frame_s = _finite_number(self.frame_s, "frame_s")
        if frame_s != FRAME_SECONDS:
            raise ValueError("boundary policy requires frame_s=0.08")
        if self.candidate not in ("raw", "constant", "linear"):
            raise ValueError("candidate must be raw, constant or linear")
        if not isinstance(self.coefficients, (list, tuple)) or len(self.coefficients) != 4:
            raise ValueError("coefficients must contain exactly four numbers")
        coefficients = tuple(_finite_number(x, "coefficient") for x in self.coefficients)
        if self.candidate == "raw" and any(coefficients):
            raise ValueError("raw policy requires zero coefficients")
        if self.candidate == "constant" and any(coefficients[1:]):
            raise ValueError("constant policy requires zero feature coefficients")
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "frame_s", frame_s)


def load_policy(path):
    """Load validated runtime parameters; ignore optional fitting provenance."""
    try:
        payload = json.loads(Path(path).read_text())
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError("boundary policy must be valid JSON") from error
    required = {"schema_version", "frame_s", "stack", "coefficients", "candidate"}
    if not isinstance(payload, dict) or not required.issubset(payload):
        raise ValueError("boundary policy is missing required fields")
    return BoundaryPolicy(**{key: payload[key] for key in required})


def feature_vector(entry, index, final):
    """Return intercept, clipped CTC span, first-word flag and final-word flag.

    ``final`` describes this word, and may be true only when its utterance-final
    status is known. No next-word offsets or total utterance length are needed.
    """
    if isinstance(index, bool) or not isinstance(index, Integral) or index < 0:
        raise ValueError("word index must be a nonnegative integer")
    if not isinstance(final, bool):
        raise ValueError("final must be a boolean")
    try:
        start = _finite_number(entry["start_offset"], "CTC start_offset")
        end = _finite_number(entry["end_offset"], "CTC end_offset")
    except (KeyError, TypeError) as error:
        raise ValueError("CTC offsets are required") from error
    if start < 0 or end < 0:
        raise ValueError("CTC offsets must be nonnegative")
    span = min(2.0, max(0.0, (end - start + 1) * FRAME_SECONDS))
    return (1.0, span, float(index == 0), float(final))


def corrected_end_s(entry, index, final, policy):
    """Predict an endpoint in seconds with a bounded learned correction."""
    if not isinstance(policy, BoundaryPolicy):
        raise ValueError("policy must be a BoundaryPolicy")
    features = feature_vector(entry, index, final)
    raw_end_s = (float(entry["end_offset"]) + 1) * policy.frame_s
    correction = sum(weight * value for weight, value in zip(policy.coefficients, features))
    if math.isnan(correction):
        raise ValueError("boundary correction is undefined")
    correction = min(MAX_CORRECTION_SECONDS, max(-MAX_CORRECTION_SECONDS, correction))
    return max(0.0, raw_end_s + correction)
