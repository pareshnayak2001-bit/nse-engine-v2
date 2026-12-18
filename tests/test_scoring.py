import pytest

from nse_engine.research.scoring import weighted_score


def test_weighted_score() -> None:
    assert weighted_score({"quality": 80.0, "momentum": 60.0}, {"quality": 0.5, "momentum": 0.5}) == 70.0


def test_missing_feature_is_renormalized() -> None:
    assert weighted_score({"quality": 80.0, "momentum": None}, {"quality": 0.5, "momentum": 0.5}) == 40.0


def test_rejects_unknown_feature() -> None:
    with pytest.raises(ValueError):
        weighted_score({"quality": 80.0, "unknown": 2.0}, {"quality": 1.0})


def test_rejects_zero_available_weights() -> None:
    with pytest.raises(ValueError):
        weighted_score({"quality": 80.0}, {"quality": 0.0})
