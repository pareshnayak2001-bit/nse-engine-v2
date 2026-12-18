from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nse_engine.ingestion.csv_prices import import_price_csv
from nse_engine.storage.sqlite_store import SQLiteStore


def test_imports_valid_rows_and_quarantines_bad_rows(tmp_path: Path) -> None:
    source = tmp_path / "prices.csv"
    pd.DataFrame(
        {
            "SYMBOL": ["ABC", "BAD"],
            "DATE": ["02-01-2026", "02-01-2026"],
            "OPEN": [100, 100],
            "HIGH": [110, 90],
            "LOW": [95, 95],
            "CLOSE": [105, 105],
            "VOLUME": [1000, 200],
        }
    ).to_csv(source, index=False)

    rejects = tmp_path / "rejects" / "bad_rows.csv"
    database = tmp_path / "research.sqlite"
    with SQLiteStore(database) as store:
        result = import_price_csv(
            source,
            store,
            source="test-csv",
            retrieved_at=datetime(2026, 1, 3, tzinfo=UTC),
            rejected_csv_path=rejects,
        )
        assert result.rows_seen == 2
        assert result.rows_inserted == 1
        assert result.rows_rejected == 1
        assert store.count("daily_prices") == 1
        assert store.count("ingestion_runs") == 1

    assert rejects.exists()
    rejected = pd.read_csv(rejects)
    assert len(rejected) == 1
    assert rejected.loc[0, "_row_number"] == 3


def test_reimport_updates_existing_symbol_date(tmp_path: Path) -> None:
    source = tmp_path / "prices.csv"
    pd.DataFrame(
        {
            "symbol": ["ABC"],
            "trading_date": ["2026-01-02"],
            "open": [100],
            "high": [110],
            "low": [95],
            "close": [105],
            "volume": [1000],
        }
    ).to_csv(source, index=False)

    with SQLiteStore(tmp_path / "research.sqlite") as store:
        first = import_price_csv(source, store, source="provider-a")
        second = import_price_csv(source, store, source="provider-b")
        assert first.rows_inserted == 1
        assert second.rows_inserted == 1
        assert store.count("daily_prices") == 1


def test_supports_modern_nse_bhavcopy_headers(tmp_path: Path) -> None:
    source = tmp_path / "bhavcopy.csv"
    pd.DataFrame(
        {
            "TckrSymb": ["ABC"],
            "TradDt": ["2026-01-02"],
            "OpnPric": [100],
            "HghPric": [110],
            "LwPric": [95],
            "ClsPric": [105],
            "TtlTradgVol": [1000],
        }
    ).to_csv(source, index=False)

    with SQLiteStore(tmp_path / "research.sqlite") as store:
        result = import_price_csv(source, store, source="NSE bhavcopy")
        assert result.rows_seen == 1
        assert result.rows_inserted == 1
        assert result.rows_rejected == 0


def test_duplicate_rows_in_one_file_are_rejected(tmp_path: Path) -> None:
    source = tmp_path / "duplicates.csv"
    row = {
        "symbol": "ABC",
        "trading_date": "2026-01-02",
        "open": 100,
        "high": 110,
        "low": 95,
        "close": 105,
        "volume": 1000,
    }
    pd.DataFrame([row, row]).to_csv(source, index=False)

    with SQLiteStore(tmp_path / "research.sqlite") as store:
        result = import_price_csv(source, store, source="duplicate-test")
        assert result.rows_seen == 2
        assert result.rows_inserted == 1
        assert result.rows_rejected == 1
        assert store.count("daily_prices") == 1
