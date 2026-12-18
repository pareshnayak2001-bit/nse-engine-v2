"""CSV ingestion for NSE instrument master files."""

import re
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from nse_engine.domain.instrument import Instrument
from nse_engine.storage.sqlite_store import SQLiteStore


def import_instrument_csv(
    csv_path: str | Path,
    store: SQLiteStore,
    *,
    source: str,
) -> tuple[int, int, tuple[str, ...]]:
    """Import an instrument file with common NSE-style column names."""
    frame = pd.read_csv(csv_path)
    columns = {
        re.sub(r"[^a-z0-9]+", "_", str(column).lower()).strip("_"): str(column)
        for column in frame.columns
    }
    aliases = {
        "symbol": ("symbol", "tradingsymbol", "ticker"),
        "company_name": ("company_name", "name_of_company", "security_name", "name"),
    }
    mapping: dict[str, str] = {}
    for canonical, candidates in aliases.items():
        for candidate in candidates:
            if candidate in columns:
                mapping[canonical] = columns[candidate]
                break
    missing = set(aliases).difference(mapping)
    if missing:
        raise ValueError(f"instrument CSV is missing columns: {sorted(missing)}")

    instruments: list[Instrument] = []
    errors: list[str] = []
    for index, row in frame.iterrows():
        try:
            isin_column = columns.get("isin") or columns.get("isin_number")
            series_column = columns.get("series")
            symbol_value = row[mapping["symbol"]]
            company_value = row[mapping["company_name"]]
            if pd.isna(symbol_value) or pd.isna(company_value):
                raise ValueError("symbol and company name are required")
            instrument = Instrument(
                symbol=str(symbol_value),
                company_name=str(company_value),
                isin=(
                    str(row[isin_column])
                    if isin_column and pd.notna(row[isin_column])
                    else None
                ),
                series=(
                    str(row[series_column])
                    if series_column and pd.notna(row[series_column])
                    else "EQ"
                ),
                source=source,
            )
            instruments.append(instrument)
        except (ValidationError, ValueError, TypeError) as exc:
            errors.append(f"row {int(index) + 2}: {exc}")

    inserted = store.upsert_instruments(instruments)
    store.record_ingestion(
        dataset="instruments",
        source=source,
        started_at=datetime.now(UTC),
        rows_seen=len(frame),
        rows_inserted=inserted,
        rows_rejected=len(errors),
        status="success" if not errors else ("partial" if instruments else "failed"),
        details="; ".join(errors[:20]),
    )
    return len(frame), inserted, tuple(errors)
