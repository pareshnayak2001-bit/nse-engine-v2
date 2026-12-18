"""Forward-return labels for supervised research and model evaluation."""

from collections.abc import Mapping
from math import isfinite

import pandas as pd

DEFAULT_HORIZONS: dict[str, int] = {
    "3m": 63,
    "6m": 126,
    "12m": 252,
}


def add_forward_return_labels(
    prices: pd.DataFrame,
    horizons: Mapping[str, int] = DEFAULT_HORIZONS,
    *,
    symbol_col: str = "symbol",
    date_col: str = "trading_date",
    entry_price_col: str = "open",
    exit_price_col: str = "close",
    buy_cost_bps: float = 0.0,
    sell_cost_bps: float = 0.0,
) -> pd.DataFrame:
    """Add forward returns to rows representing a signal formed after the close.

    A signal on session t is assumed to be formed after that session's close.
    Entry therefore occurs at the next session's open and exit occurs at the
    close of session t + horizon_sessions. Use consistently adjusted open and
    close prices so corporate actions do not distort labels.

    Costs are proportional execution haircuts. This is not a portfolio
    backtest and does not model market impact, taxes, liquidity or partial fills.
    """
    if prices.empty:
        return prices.copy()
    if not horizons:
        raise ValueError("at least one horizon is required")
    for name, sessions in horizons.items():
        if not name or not isinstance(sessions, int) or isinstance(sessions, bool) or sessions < 1:
            raise ValueError("horizon names must be non-empty and sessions positive integers")
    for cost in (buy_cost_bps, sell_cost_bps):
        if not isfinite(cost) or cost < 0 or cost >= 10_000:
            raise ValueError("execution costs must be finite and between 0 and 10,000 bps")

    required = {symbol_col, date_col, entry_price_col, exit_price_col}
    missing = required.difference(prices.columns)
    if missing:
        raise ValueError(f"missing required columns: {sorted(missing)}")

    result = prices.copy()
    if result[symbol_col].isna().any() or result[date_col].isna().any():
        raise ValueError("symbol and trading date cannot be null")

    result[date_col] = pd.to_datetime(result[date_col], errors="raise")
    result[entry_price_col] = pd.to_numeric(result[entry_price_col], errors="raise")
    result[exit_price_col] = pd.to_numeric(result[exit_price_col], errors="raise")

    for column in (entry_price_col, exit_price_col):
        invalid = result[column].dropna() <= 0
        if invalid.any():
            raise ValueError(f"{column} must contain only positive prices or missing values")

    result = result.sort_values([symbol_col, date_col]).reset_index(drop=True)
    if result.duplicated([symbol_col, date_col]).any():
        raise ValueError("duplicate symbol/trading_date rows are not allowed")

    buy_multiplier = 1.0 + buy_cost_bps / 10_000.0
    sell_multiplier = 1.0 - sell_cost_bps / 10_000.0

    for horizon_name, sessions in horizons.items():
        label_column = f"forward_return_{horizon_name}"
        result[label_column] = float("nan")
        for positions in result.groupby(symbol_col, sort=False).indices.values():
            group = result.loc[positions]
            entry = group[entry_price_col].shift(-1)
            exit_price = group[exit_price_col].shift(-sessions)
            denominator = entry * buy_multiplier
            net_return = (exit_price * sell_multiplier / denominator) - 1.0
            result.loc[positions, label_column] = net_return.to_numpy()

    return result
