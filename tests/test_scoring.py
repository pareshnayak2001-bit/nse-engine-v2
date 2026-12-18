import pytest

from nse_engine.research.scoring import weighted_score


def test_weighted_score() -> None:
    values = {"quality": 80.0, "momentum": 60.0}
    weights = {"quality": 0.5, "momentum": 0.5}
    assert weighted_score(values, weights) == 70.0


def test_missing_feature_is_renormalized() -> None:
    values = {"quality": 80.0, "momentum": None}
    weights = {"quality": 0.5, "momentum": 0.5}
    assert weighted_score(values, weights) == 80.0


def test_rejects_unknown_feature() -> None:
    with pytest.raises(ValueError):
        weighted_score({"quality": 80.0, "unknown": 2.0}, {"quality": 1.0})


def test_rejects_zero_available_weights() -> None:
    with pytest.raises(ValueError):
        weighted_score({"quality": 80.0}, {"quality": 0.0})
