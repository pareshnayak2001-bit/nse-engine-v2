from pathlib import Path

import pandas as pd
import pytest
from pydantic import ValidationError

from nse_engine.domain.corporate_action import CorporateAction
from nse_engine.ingestion.csv_instruments import import_instrument_csv
from nse_engine.storage.sqlite_store import SQLiteStore


def test_imports_standard_nse_instrument_headers(tmp_path: Path) -> None:
    source = tmp_path / "instruments.csv"
    pd.DataFrame(
        {
            "SYMBOL": ["ABC"],
            "NAME OF COMPANY": ["ABC Industries Limited"],
            "SERIES": ["EQ"],
            "ISIN NUMBER": ["INE000A01000"],
        }
    ).to_csv(source, index=False)

    with SQLiteStore(tmp_path / "research.sqlite") as store:
        seen, inserted, errors = import_instrument_csv(
            source,
            store,
            source="NSE instrument master",
        )
        assert seen == 1
        assert inserted == 1
        assert errors == ()
        assert store.count("instruments") == 1


def test_split_requires_ratio() -> None:
    with pytest.raises(ValidationError):
        CorporateAction(
            symbol="ABC",
            action_type="split",
            ex_date="2026-01-02",
            source="test",
            retrieved_at="2026-01-03T00:00:00Z",
        )


def test_dividend_requires_cash_amount() -> None:
    with pytest.raises(ValidationError):
        CorporateAction(
            symbol="ABC",
            action_type="dividend",
            ex_date="2026-01-02",
            source="test",
            retrieved_at="2026-01-03T00:00:00Z",
        )
