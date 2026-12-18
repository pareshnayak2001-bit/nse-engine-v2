from datetime import date, datetime, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from nse_engine.domain.fundamentals import FundamentalObservation
from nse_engine.research.point_in_time import observations_available_as_of


def observation(published_at: datetime, value: str = "100") -> FundamentalObservation:
    return FundamentalObservation(
        symbol="ABC",
        metric="revenue",
        period_end=date(2026, 3, 31),
        published_at=published_at,
        value=Decimal(value),
        source="test-provider",
        retrieved_at=datetime(2026, 5, 20, tzinfo=timezone.utc),
    )


def test_future_publication_is_not_visible() -> None:
    early = observation(datetime(2026, 5, 10, tzinfo=timezone.utc), "100")
    late = observation(datetime(2026, 5, 20, tzinfo=timezone.utc), "120")
    visible = observations_available_as_of(
        [late, early],
        datetime(2026, 5, 15, tzinfo=timezone.utc),
    )
    assert visible == [early]


def test_naive_as_of_timestamp_is_rejected() -> None:
    with pytest.raises(ValueError):
        observations_available_as_of([], datetime(2026, 5, 15))


def test_naive_publication_timestamp_is_rejected() -> None:
    with pytest.raises(ValidationError):
        observation(datetime(2026, 5, 10))


def test_publication_cannot_precede_period_end() -> None:
    with pytest.raises(ValidationError):
        FundamentalObservation(
            symbol="ABC",
            metric="revenue",
            period_end=date(2026, 3, 31),
            published_at=datetime(2026, 3, 30, tzinfo=timezone.utc),
            value=Decimal("100"),
            source="test-provider",
            retrieved_at=datetime(2026, 4, 1, tzinfo=timezone.utc),
        )
