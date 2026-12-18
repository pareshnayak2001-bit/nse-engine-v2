"""SQLite persistence for instruments, prices and corporate actions."""

from datetime import UTC, datetime
from pathlib import Path
from sqlite3 import Row, connect
from typing import Any

from nse_engine.domain.corporate_action import CorporateAction
from nse_engine.domain.instrument import Instrument
from nse_engine.domain.market_data import OHLCVBar


SCHEMA = """
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS instruments (
    symbol TEXT PRIMARY KEY,
    company_name TEXT NOT NULL,
    exchange TEXT NOT NULL,
    series TEXT NOT NULL,
    isin TEXT,
    listing_date TEXT,
    delisting_date TEXT,
    face_value TEXT,
    lot_size INTEGER NOT NULL,
    source TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    PRIMARY KEY(exchange, symbol, series)
);

CREATE TABLE IF NOT EXISTS daily_prices (
    symbol TEXT NOT NULL,
    trading_date TEXT NOT NULL,
    open REAL NOT NULL CHECK(open > 0),
    high REAL NOT NULL CHECK(high > 0),
    low REAL NOT NULL CHECK(low > 0),
    close REAL NOT NULL CHECK(close > 0),
    volume INTEGER NOT NULL CHECK(volume >= 0),
    currency TEXT NOT NULL,
    source TEXT NOT NULL,
    retrieved_at TEXT NOT NULL,
    PRIMARY KEY(symbol, trading_date)
);

CREATE INDEX IF NOT EXISTS idx_daily_prices_date
ON daily_prices(trading_date);

CREATE TABLE IF NOT EXISTS corporate_actions (
    symbol TEXT NOT NULL,
    action_type TEXT NOT NULL,
    ex_date TEXT NOT NULL,
    record_date TEXT,
    ratio TEXT,
    cash_amount TEXT,
    currency TEXT NOT NULL,
    source TEXT NOT NULL,
    retrieved_at TEXT NOT NULL,
    PRIMARY KEY(symbol, action_type, ex_date, source)
);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    dataset TEXT NOT NULL,
    source TEXT NOT NULL,
    started_at TEXT NOT NULL,
    completed_at TEXT NOT NULL,
    rows_seen INTEGER NOT NULL,
    rows_inserted INTEGER NOT NULL,
    rows_rejected INTEGER NOT NULL,
    status TEXT NOT NULL,
    details TEXT
);
"""


class SQLiteStore:
    """Small local database; no server or subscription is required."""

    def __init__(self, database_path: str | Path) -> None:
        self.database_path = Path(database_path)
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = connect(self.database_path)
        self.connection.row_factory = Row
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.executescript(SCHEMA)
        self.connection.commit()

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> "SQLiteStore":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def upsert_instruments(self, instruments: list[Instrument]) -> int:
        now = datetime.now(UTC).isoformat()
        rows = [
            (
                item.symbol,
                item.company_name,
                item.exchange,
                item.series,
                item.isin,
                item.listing_date.isoformat() if item.listing_date else None,
                item.delisting_date.isoformat() if item.delisting_date else None,
                str(item.face_value) if item.face_value is not None else None,
                item.lot_size,
                item.source,
                now,
            )
            for item in instruments
        ]
        with self.connection:
            self.connection.executemany(
                """
                INSERT INTO instruments VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(exchange, symbol, series) DO UPDATE SET
                    company_name=excluded.company_name,
                    exchange=excluded.exchange,
                    series=excluded.series,
                    isin=excluded.isin,
                    listing_date=excluded.listing_date,
                    delisting_date=excluded.delisting_date,
                    face_value=excluded.face_value,
                    lot_size=excluded.lot_size,
                    source=excluded.source,
                    updated_at=excluded.updated_at
                """,
                rows,
            )
        return len(rows)

    def upsert_prices(self, bars: list[OHLCVBar]) -> int:
        rows = [
            (
                item.symbol.strip().upper(),
                item.trading_date.isoformat(),
                float(item.open),
                float(item.high),
                float(item.low),
                float(item.close),
                item.volume,
                item.currency,
                item.source,
                item.retrieved_at.isoformat(),
            )
            for item in bars
        ]
        with self.connection:
            self.connection.executemany(
                """
                INSERT INTO daily_prices VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, trading_date) DO UPDATE SET
                    open=excluded.open,
                    high=excluded.high,
                    low=excluded.low,
                    close=excluded.close,
                    volume=excluded.volume,
                    currency=excluded.currency,
                    source=excluded.source,
                    retrieved_at=excluded.retrieved_at
                """,
                rows,
            )
        return len(rows)

    def upsert_corporate_actions(self, actions: list[CorporateAction]) -> int:
        rows = [
            (
                item.symbol,
                item.action_type,
                item.ex_date.isoformat(),
                item.record_date.isoformat() if item.record_date else None,
                str(item.ratio) if item.ratio is not None else None,
                str(item.cash_amount) if item.cash_amount is not None else None,
                item.currency,
                item.source,
                item.retrieved_at.isoformat(),
            )
            for item in actions
        ]
        with self.connection:
            self.connection.executemany(
                """
                INSERT INTO corporate_actions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol, action_type, ex_date, source) DO UPDATE SET
                    record_date=excluded.record_date,
                    ratio=excluded.ratio,
                    cash_amount=excluded.cash_amount,
                    currency=excluded.currency,
                    retrieved_at=excluded.retrieved_at
                """,
                rows,
            )
        return len(rows)

    def record_ingestion(
        self,
        *,
        dataset: str,
        source: str,
        started_at: datetime,
        rows_seen: int,
        rows_inserted: int,
        rows_rejected: int,
        status: str,
        details: str = "",
    ) -> int:
        completed_at = datetime.now(UTC)
        with self.connection:
            cursor = self.connection.execute(
                """
                INSERT INTO ingestion_runs
                (dataset, source, started_at, completed_at, rows_seen,
                 rows_inserted, rows_rejected, status, details)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    dataset,
                    source,
                    started_at.isoformat(),
                    completed_at.isoformat(),
                    rows_seen,
                    rows_inserted,
                    rows_rejected,
                    status,
                    details,
                ),
            )
        return int(cursor.lastrowid)

    def count(self, table: str) -> int:
        allowed = {"instruments", "daily_prices", "corporate_actions", "ingestion_runs"}
        if table not in allowed:
            raise ValueError(f"unsupported table: {table}")
        row: Any = self.connection.execute(f"SELECT COUNT(*) AS n FROM {table}").fetchone()
        return int(row["n"])
