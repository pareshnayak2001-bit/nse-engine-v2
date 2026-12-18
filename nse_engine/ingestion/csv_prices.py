"""CSV ingestion for daily OHLCV files from user-selected sources."""

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from nse_engine.domain.market_data import OHLCVBar
from nse_engine.storage.sqlite_store import SQLiteStore


ALIASES = {
    "symbol": (
        "symbol", "ticker", "tradingsymbol", "sc_name", "tckrsymb", "tckr_symb"
    ),
    "trading_date": (
        "trading_date", "date", "timestamp", "trade_date", "date1", "trad_dt", "traddt"
    ),
    "open": ("open", "open_price", "open_price_rs", "opnpric"),
    "high": ("high", "high_price", "high_price_rs", "hghpric"),
    "low": ("low", "low_price", "low_price_rs", "lwpric"),
    "close": ("close", "close_price", "close_price_rs", "last", "clspric"),
    "volume": (
        "volume", "traded_qty", "total_traded_quantity", "qty",
        "ttl_tradg_vol", "ttl_trd_qnty", "ttltradgvol",
    ),
}


@dataclass(frozen=True)
class PriceImportResult:
    rows_seen: int
    rows_inserted: int
    rows_rejected: int
    errors: tuple[str, ...]


def _normalized_columns(frame: pd.DataFrame) -> dict[str, str]:
    actual = {
        str(column).strip().lower().replace(" ", "_"): str(column)
        for column in frame.columns
    }
    mapping: dict[str, str] = {}
    for canonical, aliases in ALIASES.items():
        for alias in aliases:
            if alias in actual:
                mapping[canonical] = actual[alias]
                break
    missing = set(ALIASES).difference(mapping)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")
    return mapping


def _parse_volume(value: object) -> int:
    numeric = float(value)
    if not numeric.is_integer() or numeric < 0:
        raise ValueError("volume must be a non-negative whole number")
    return int(numeric)


def import_price_csv(
    csv_path: str | Path,
    store: SQLiteStore,
    *,
    source: str,
    retrieved_at: datetime | None = None,
    rejected_csv_path: str | Path | None = None,
) -> PriceImportResult:
    """Validate and import a daily-price CSV, preserving rejected rows separately."""
    started_at = datetime.now(UTC)
    retrieved = retrieved_at or started_at
    if retrieved.tzinfo is None or retrieved.utcoffset() is None:
        raise ValueError("retrieved_at must be timezone-aware")
    if not source.strip():
        raise ValueError("source must not be blank")

    frame = pd.read_csv(csv_path, thousands=",")
    mapping = _normalized_columns(frame)
    bars: list[OHLCVBar] = []
    seen_keys: set[tuple[str, object]] = set()
    rejected: list[dict[str, object]] = []
    errors: list[str] = []

    for row_number, row in frame.iterrows():
        raw = row.to_dict()
        try:
            symbol_value = row[mapping["symbol"]]
            if pd.isna(symbol_value):
                raise ValueError("symbol is missing")
            symbol = str(symbol_value).strip().upper()
            trading_date = pd.to_datetime(
                row[mapping["trading_date"]], dayfirst=True
            ).date()
            key = (symbol, trading_date)
            record = {
                "symbol": symbol,
                "trading_date": trading_date,
                "open": row[mapping["open"]],
                "high": row[mapping["high"]],
                "low": row[mapping["low"]],
                "close": row[mapping["close"]],
                "volume": _parse_volume(row[mapping["volume"]]),
                "source": source.strip(),
                "retrieved_at": retrieved,
            }
            bar = OHLCVBar.model_validate(record)
            if key in seen_keys:
                raise ValueError("duplicate symbol/trading_date in input file")
            seen_keys.add(key)
            bars.append(bar)
        except (ValueError, TypeError, ValidationError, OverflowError) as exc:
            raw["_row_number"] = int(row_number) + 2
            raw["_error"] = str(exc)
            rejected.append(raw)
            errors.append(f"row {int(row_number) + 2}: {exc}")

    if rejected_csv_path is not None and rejected:
        rejected_path = Path(rejected_csv_path)
        rejected_path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rejected).to_csv(rejected_path, index=False)

    inserted = store.upsert_prices(bars)
    status = "success" if not rejected else ("partial" if bars else "failed")
    store.record_ingestion(
        dataset="daily_prices",
        source=source,
        started_at=started_at,
        rows_seen=len(frame),
        rows_inserted=inserted,
        rows_rejected=len(rejected),
        status=status,
        details="; ".join(errors[:20]),
    )
    return PriceImportResult(
        rows_seen=len(frame),
        rows_inserted=inserted,
        rows_rejected=len(rejected),
        errors=tuple(errors),
    )
