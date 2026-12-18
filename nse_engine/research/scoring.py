"""Leakage-conscious scoring primitives.

Scores are descriptive research signals, not recommendations or return predictions.
Feature construction and point-in-time eligibility must be handled upstream.
"""

from collections.abc import Mapping
from math import isfinite


def weighted_score(
    values: Mapping[str, float | None],
    weights: Mapping[str, float],
) -> float:
    """Calculate a weighted mean over available finite features.

    Missing features are excluded and the remaining weights are renormalized.
    Negative weights are allowed for risk or valuation penalties. At least one
    non-zero available weight is required.
    """
    if not weights:
        raise ValueError("weights must not be empty")

    unknown = set(values) - set(weights)
    if unknown:
        raise ValueError(f"values contain features without weights: {sorted(unknown)}")

    usable: list[tuple[float, float]] = []
    for feature, weight in weights.items():
        if not isfinite(weight):
            raise ValueError(f"weight for {feature!r} must be finite")
        value = values.get(feature)
        if value is None:
            continue
        if not isfinite(value):
            continue
        usable.append((value, weight))

    denominator = sum(abs(weight) for _, weight in usable)
    if denominator == 0:
        raise ValueError("no usable non-zero weights")
    return sum(value * weight for value, weight in usable) / denominator
