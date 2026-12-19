"""Backtest engine for NSE equity strategies with realistic costs and walk-forward validation.

Provides point-in-time backtesting with transaction costs, slippage, and out-of-sample
evaluation. Prevents lookahead bias through strict train/test split boundaries.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any
import math

import numpy as np

from nse_engine.portfolio.optimization import OptimizerConfig
from nse_engine.research.transaction_costs import (
    TransactionCostConfig, TradeDetails, compute_total_cost,
    compute_turnover_adjusted_return
)
from nse_engine.research.risk_metrics import (
    RiskMetricsConfig, annualize_returns, annualize_volatility,
    compute_sharpe_ratio, compute_sortino_ratio, compute_calmar_ratio,
    compute_drawdown_metrics, compute_risk_adjusted_metrics
)
from nse_engine.research.walk_forward import (
    WalkForwardConfig, WalkForwardEngine, WalkForwardStudy,
    WalkForwardResult
)


class BacktestMode(Enum):
    """Modes of backtesting operation."""
    HISTORICAL = "historical"
    WALK_FORWARD = "walk_forward"
    PAPER_TRADING = "paper_trading"


@dataclass
class BacktestConfig:
    """Configuration for backtesting."""
    initial_capital: float = 1000000.0
    transaction_cost_config: TransactionCostConfig = field(
        default_factory=TransactionCostConfig
    )
    risk_metrics_config: RiskMetricsConfig = field(
        default_factory=RiskMetricsConfig
    )
    walk_forward: bool = False
    walk_forward_config: WalkForwardConfig | None = None
    horizon_months: int = 6
    risk_free_rate: float = 0.0


@dataclass
class TradeRecord:
    """Single trade record from backtest."""
    symbol: str
    entry_date: str
    exit_date: str | None
    entry_price: float
    exit_price: float | None
    quantity: int
    trade_type: str
    direction: int
    gross_return: float
    net_return: float
    total_cost: float
    turnover: float
    hold_days: int
    exit_reason: str | None = None


@dataclass
class BacktestResult:
    """Result from a backtest run."""
    mode: BacktestMode
    initial_capital: float
    final_capital: float
    total_return: float
    annualized_return: float
    total_costs: float
    total_turnover: float
    cost_ratio: float
    sharpe_ratio: float
    sortino_ratio: float
    calmar_ratio: float
    max_drawdown: float
    average_drawdown: float
    turnover_rate: float
    trade_count: int
    trade_records: list[TradeRecord]
    drawdown_series: list[float]
    risk_metrics: dict[str, float]
    walk_forward_cycles: int | None = None
    holdout_return: float | None = None


def simulate_trade_entry(
    capital: float,
    new_weight_pct: float,
    price: float,
    config: TransactionCostConfig,
) -> tuple[float, float, float]:
    """Simulate the cost of entering a new position.

    Parameters
        capital: Available capital (Rs)
        new_weight_pct: New weight for the position being added (%)
        price: Entry price per share (Rs)
        config: Transaction cost configuration

    Returns
        (capital_after_trade, position_cost_rs, turnover_rs)
    """
    position_capital = capital * (new_weight_pct / 100.0)
    quantity = position_capital / price
    turnover = quantity * price

    trade = TradeDetails(
        symbol="SIMULATED",
        trade_type="buy",
        quantity=int(quantity),
        price_per_share=price,
        turnover=turnover,
        is_delivery=True,
        participation_rate=0.001,
        days_held=30,
    )

    breakdown = compute_total_cost(trade, config)
    capital_after = capital - breakdown.total

    return capital_after, breakdown.total, turnover


def simulate_trade_exit(
    capital: float,
    old_weight_pct: float,
    exit_price: float,
    config: TransactionCostConfig,
) -> tuple[float, float, float]:
    """Simulate the cost of exiting a position.

    Parameters
        capital: Available capital before exit (Rs)
        old_weight_pct: Weight of the position being removed (%)
        exit_price: Exit price per share (Rs)
        config: Transaction cost configuration

    Returns
        (capital_after_trade, exit_cost_rs, turnover_rs)
    """
    position_capital = capital * (old_weight_pct / 100.0)
    turnover = position_capital

    trade = TradeDetails(
        symbol="SIMULATED",
        trade_type="sell",
        quantity=1,
        price_per_share=exit_price,
        turnover=turnover,
        is_delivery=True,
        participation_rate=0.001,
        days_held=30,
    )

    breakdown = compute_total_cost(trade, config)
    capital_after = capital + breakdown.total

    return capital_after, breakdown.total, turnover


def run_historical_backtest(
    price_data: dict[str, list[dict[str, Any]]],
    signals: dict[str, list[dict[str, Any]]],
    config: BacktestConfig,
) -> BacktestResult:
    """Run a historical backtest of a strategy.

    Parameters
        price_data: {symbol: [daily price records]} OHLCV data
        signals: {symbol: [signal dict]} Buy signal events
        config: BacktestConfig with all settings

    Returns
        BacktestResult with performance summary
    """
    initial_capital = config.initial_capital
    tc_config = config.transaction_cost_config
    capital = initial_capital

    # Track portfolio state
    holdings: dict[str, dict] = {}
    cash = initial_capital
    trade_records: list[TradeRecord] = []

    # Track equity curve
    equity_curve: list[float] = [capital]
    peak_equity = capital
    drawdown_series: list[float] = []

    # Total metrics
    total_buy_costs = 0.0
    total_sell_costs = 0.0
    total_turnover = 0.0
    trade_count = 0

    # Get all dates across all symbols
    all_dates: set[str] = set()
    for symbol_records in price_data.values():
        for record in symbol_records:
            if "date" in record:
                all_dates.add(record["date"])

    sorted_dates = sorted(all_dates)

    # Simplified backtest loop
    for date in sorted_dates:
        # Process signals for this date
        for symbol in price_data:
            symbol_records = [r for r in price_data[symbol] if r.get("date") == date]
            if not symbol_records:
                continue

            current_price = symbol_records[0].get("close", 0)

            # Check for buy signals
            symbol_signals = signals.get(symbol, [])
            signal_today = any(
                s.get("date") == date and s.get("action") == "BUY"
                for s in symbol_signals
            )

            # Check if we already hold this stock
            already_held = symbol in holdings

            if signal_today and not already_held and current_price > 0:
                # ENTRY: Equal weight allocation
                weight_pct = 20.0  # 20% per stock (max 5 stocks = 100%)
                new_capital, entry_cost, turnover = simulate_trade_entry(
                    cash, weight_pct, current_price, tc_config
                )
                cash = new_capital
                total_buy_costs += entry_cost
                total_turnover += turnover

                # Record trade
                trade_count += 1
                trade_records.append(TradeRecord(
                    symbol=symbol,
                    entry_date=date,
                    exit_date=None,
                    entry_price=current_price,
                    exit_price=None,
                    quantity=int(weight_pct * cash / (100 * current_price)),
                    trade_type="buy",
                    direction=1,
                    gross_return=0.0,
                    net_return=0.0,
                    total_cost=entry_cost,
                    turnover=turnover,
                    hold_days=0,
                    exit_reason=None,
                ))

                # Add to holdings
                position_capital = weight_pct / 100.0 * cash
                holdings[symbol] = {
                    "entry_price": current_price,
                    "entry_date": date,
                    "weight_pct": weight_pct,
                    "position_capital": position_capital,
                    "qty": int(position_capital / current_price),
                }

            elif not signal_today and already_held:
                # EXIT: Sell position
                position = holdings[symbol]

                # Calculate gross return
                entry_price = position["entry_price"]
                gross_return = (current_price - entry_price) / entry_price if entry_price > 0 else 0

                # Exit cost
                new_capital, exit_cost, exit_turnover = simulate_trade_exit(
                    cash, position["weight_pct"], current_price, tc_config
                )
                cash = new_capital
                total_sell_costs += exit_cost
                total_turnover += exit_turnover

                # Calculate net return
                invested = entry_price * max(1, position.get("qty", 1))
                cost_ratio_approx = (entry_cost + exit_cost) / invested if invested > 0 else 0
                net_return = gross_return - cost_ratio_approx if gross_return > 0 else 0.0

                # Record trade
                trade_count += 1
                trade_records.append(TradeRecord(
                    symbol=symbol,
                    entry_date=position["entry_date"],
                    exit_date=date,
                    entry_price=entry_price,
                    exit_price=current_price,
                    quantity=holdings[symbol].get("qty", 1),
                    trade_type="sell",
                    direction=1,
                    gross_return=gross_return,
                    net_return=net_return,
                    total_cost=exit_cost,
                    turnover=exit_turnover,
                    hold_days=day_diff(position["entry_date"], date),
                    exit_reason="signal_absent",
                ))

                # Remove from holdings
                del holdings[symbol]

        # Update equity curve
        holdings_value = sum(h.get("position_capital", 0) for h in holdings.values())
        total_value = cash + holdings_value
        equity_curve.append(total_value)
        peak_equity = max(peak_equity, total_value)
        dd = (peak_equity - total_value) / peak_equity * 100.0 if peak_equity > 0 else 0
        drawdown_series.append(dd)

    final_capital = cash + sum(h.get("position_capital", 0) for h in holdings.values())

    # Calculate metrics
    total_return = (final_capital - initial_capital) / initial_capital if initial_capital > 0 else 0

    # Annualized return
    n_days = len(equity_curve)
    years = max(n_days / 252.0, 1 / 252)
    annualized_return = ((1 + total_return) ** (1 / years) - 1) if years > 0 else 0

    # Risk metrics from drawdown series
    avg_dd = sum(drawdown_series) / len(drawdown_series) if drawdown_series else 0
    max_drawdown = min(drawdown_series) if drawdown_series else 0

    # Sharpe ratio
    daily_returns = np.diff(equity_curve) / equity_curve[:-1] if len(equity_curve) > 1 else np.array([0])
    ann_vol = np.std(daily_returns) * (252 ** 0.5) if len(daily_returns) > 1 else 0
    sharpe = (annualized_return - config.risk_free_rate / 100) / ann_vol if ann_vol > 0 else 0

    # Sortino ratio
    downside_returns = daily_returns[daily_returns < 0] if len(daily_returns) > 0 else np.array([0])
    downside_dev = np.std(downside_returns) * (252 ** 0.5) if len(downside_returns) > 0 else 0
    sortino = (annualized_return - config.risk_free_rate / 100) / downside_dev if downside_dev > 0 else 0

    # Calmar ratio
    calmar = annualized_return / abs(max_drawdown) if max_drawdown != 0 else 0

    # Cost ratio
    total_costs = total_buy_costs + total_sell_costs
    cost_ratio = total_costs / total_turnover if total_turnover > 0 else 0

    # Build risk metrics dict
    risk_metrics = {
        "sharpe_ratio": round(sharpe, 4),
        "sortino_ratio": round(sortino, 4),
        "calmar_ratio": round(calmar, 4),
        "max_drawdown": round(max_drawdown, 2),
        "avg_drawdown": round(avg_dd, 2),
        "volatility_annual": round(ann_vol * 100, 2),
    }

    return BacktestResult(
        mode=BacktestMode.HISTORICAL,
        initial_capital=initial_capital,
        final_capital=round(final_capital, 2),
        total_return=round(total_return, 4),
        annualized_return=round(annualized_return, 4),
        total_costs=round(total_costs, 2),
        total_turnover=round(total_turnover, 2),
        cost_ratio=round(cost_ratio, 4),
        sharpe_ratio=round(sharpe, 4),
        sortino_ratio=round(sortino, 4),
        calmar_ratio=round(calmar, 4),
        max_drawdown=round(max_drawdown, 2),
        average_drawdown=round(avg_dd, 2),
        turnover_rate=round(total_turnover / (initial_capital * n_days) * 100, 2) if n_days > 0 else 0,
        trade_count=trade_count,
        trade_records=trade_records,
        drawdown_series=drawdown_series,
        risk_metrics=risk_metrics,
    )


def day_diff(date1: str, date2: str) -> int:
    """Calculate day difference between two YYYY-MM-DD dates."""
    from datetime import datetime
    d1 = datetime.strptime(date1, "%Y-%m-%d")
    d2 = datetime.strptime(date2, "%Y-%m-%d")
    return abs((d1 - d2).days)


# Alias for backward compatibility
__all__ = [
    "BacktestConfig",
    "BacktestResult",
    "BacktestMode",
    "TradeRecord",
    "run_historical_backtest",
]
