"""CSV ingestion for corporate-action records."""

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from nse_engine.domain.corporate_action import CorporateAction
from nse_engine.storage.sqlite_store import SQLiteStore


def import_corporate_actions_csv(
    csv_path: str | Path,
    store: SQLiteStore,
    *,
    source: str,
) -> tuple[int, int, tuple[str, ...]]:
    """Import split, bonus, dividend and other corporate actions."""
    if not source.strip():
        raise ValueError("source must not be blank")
    frame = pd.read_csv(csv_path)
    columns = {
        str(column).strip().lower().replace(" ", "_"): str(column)
        for column in frame.columns
    }
    aliases = {
        "symbol": ("symbol", "ticker", "tradingsymbol", "tckrsymb"),
        "action_type": ("action_type", "type", "purpose"),
        "ex_date": ("ex_date", "exdate", "ex_dt"),
    }
    mapping: dict[str, str] = {}
    for canonical, candidates in aliases.items():
        for candidate in candidates:
            if candidate in columns:
                mapping[canonical] = columns[candidate]
                break
    missing = set(aliases).difference(mapping)
    if missing:
        raise ValueError(f"corporate-action CSV is missing columns: {sorted(missing)}")

    retrieved_at = datetime.now(UTC)
    actions: list[CorporateAction] = []
    errors: list[str] = []
    for index, row in frame.iterrows():
        try:
            ratio_col = columns.get("ratio")
            cash_col = columns.get("cash_amount") or columns.get("dividend_per_share")
            record_date_col = columns.get("record_date")
            ratio = (
                Decimal(str(row[ratio_col]))
                if ratio_col and pd.notna(row[ratio_col])
                else None
            )
            cash_amount = (
                Decimal(str(row[cash_col]))
                if cash_col and pd.notna(row[cash_col])
                else None
            )
            record_date = (
                pd.to_datetime(row[record_date_col], dayfirst=True).date()
                if record_date_col and pd.notna(row[record_date_col])
                else None
            )
            symbol_value = row[mapping["symbol"]]
            if pd.isna(symbol_value):
                raise ValueError("symbol is missing")
            action = CorporateAction(
                symbol=str(symbol_value),
                action_type=str(row[mapping["action_type"]]).strip().lower(),
                ex_date=pd.to_datetime(row[mapping["ex_date"]], dayfirst=True).date(),
                record_date=record_date,
                ratio=ratio,
                cash_amount=cash_amount,
                source=source.strip(),
                retrieved_at=retrieved_at,
            )
            actions.append(action)
        except (ValidationError, ValueError, TypeError, ArithmeticError) as exc:
            errors.append(f"row {int(index) + 2}: {exc}")

    inserted = store.upsert_corporate_actions(actions)
    store.record_ingestion(
        dataset="corporate_actions",
        source=source,
        started_at=retrieved_at,
        rows_seen=len(frame),
        rows_inserted=inserted,
        rows_rejected=len(errors),
        status="success" if not errors else ("partial" if actions else "failed"),
        details="; ".join(errors[:20]),
    )
    return len(frame), inserted, tuple(errors)
