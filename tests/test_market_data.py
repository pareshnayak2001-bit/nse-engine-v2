from datetime import date, datetime, timezone
from decimal import Decimal

import pytest
from pydantic import ValidationError

from nse_engine.domain.market_data import OHLCVBar


def make_bar(**overrides: object) -> OHLCVBar:
    values: dict[str, object] = {
        "symbol": "RELIANCE",
        "trading_date": date(2026, 1, 2),
        "open": Decimal("100"),
        "high": Decimal("110"),
        "low": Decimal("95"),
        "close": Decimal("105"),
        "volume": 1000,
        "source": "test",
        "retrieved_at": datetime(2026, 1, 3, tzinfo=timezone.utc),
    }
    values.update(overrides)
    return OHLCVBar.model_validate(values)


def test_valid_ohlcv_bar() -> None:
    bar = make_bar()
    assert bar.symbol == "RELIANCE"
    assert bar.close == Decimal("105")


def test_rejects_invalid_high() -> None:
    with pytest.raises(ValidationError):
        make_bar(high=Decimal("99"))


def test_rejects_negative_volume() -> None:
    with pytest.raises(ValidationError):
        make_bar(volume=-1)
