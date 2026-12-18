from datetime import date

import pytest
from pydantic import ValidationError

from nse_engine.domain.instrument import Instrument


def test_normalizes_symbol_and_series() -> None:
    instrument = Instrument(
        symbol=" reliance ",
        company_name=" Reliance   Industries Limited ",
        series="eq",
        source="test",
    )
    assert instrument.symbol == "RELIANCE"
    assert instrument.series == "EQ"
    assert instrument.company_name == "Reliance Industries Limited"


def test_rejects_delisting_before_listing() -> None:
    with pytest.raises(ValidationError):
        Instrument(
            symbol="ABC",
            company_name="ABC Limited",
            listing_date=date(2020, 1, 1),
            delisting_date=date(2019, 1, 1),
            source="test",
        )
