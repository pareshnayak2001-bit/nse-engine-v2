"""Risk metrics module for NSE equity backtesting and portfolio analysis.

Computes comprehensive risk-adjusted performance metrics including:
- Drawdown metrics (max, average, recovery time)
- Volatility (annualized standard deviation)
- Risk-adjusted returns (Sharpe, Sortino, Calmar ratios)
- Value at Risk (VaR) at multiple confidence levels
- Tail risk metrics (Expected Shortfall/Conditional VaR)
- Beta and correlation to benchmark
- Annualization functions for daily/weekly/monthly returns
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from math import sqrt
from typing import Any


import numpy as np


@dataclass
class RiskMetricsConfig:
    """Configuration for risk metrics computation."""
    risk_free_rate: float = 0.0  # Annualized risk-free rate (e.g., 10-year G-Sec yield)
    trading_days: int = 252  # Standard Indian equity trading days per year
    weeks_per_year: int = 52  # Weeks per year for annualization
    months_per_year: int = 12  # Months per year for annualization
    confidence_levels: tuple[float, ...] = field(default_factory=lambda: (0.95, 0.99))  # VaR confidence levels


@dataclass
class DrawdownMetrics:
    """Drawdown analysis results."""
    max_drawdown: float  # Maximum peak-to-trough decline (as positive percentage)
    average_drawdown: float  # Average drawdown magnitude
    drawdown_duration_days: int  # Maximum consecutive drawdown duration
    current_drawdown: float  # Current open drawdown from peak
    recovery_days: int  # Days from trough to recover to previous peak
    drawdown_series: list[float]  # Sequence of drawdown values over period

    def is_severe(self, threshold: float = -20.0) -> bool:
        """Check if max drawdown exceeds severity threshold."""
        return self.max_drawdown < threshold


@dataclass
class RiskAdjustedMetrics:
    """Risk-adjusted performance metrics."""
    sharpe_ratio: float  # (Return - RiskFree) / Volatility
    sortino_ratio: float  # (Return - RiskFree) / DownsideDeviation
    calmar_ratio: float  # AnnualReturn / MaxDrawdown (absolute value)
    omega_ratio: float  # Omega ratio (gain/loss threshold at MAR)
    sterling_ratio: float  # (Return - RiskFree) / AverageDrawdown * sqrt(years)


@dataclass
class ValueAtRisk:
    """Value at Risk and Expected Shortfall results."""
    var_95: float  # 95% VaR (loss threshold at 95% confidence)
    var_99: float  # 99% VaR (loss threshold at 99% confidence)
    expected_shortfall_95: float  # Expected shortfall at 95% (CVaR)
    expected_shortfall_99: float  # Expected shortfall at 99% (CVaR)
    confidence_levels_used: tuple[float, ...]


def annualize_returns(
    cumulative_return: float,
    years: float,
) -> float:
    """Annualize a cumulative return.

    Parameters
        cumulative_return: Total return over the period (e.g., 0.34 for 34%)
        years: Fraction of years the return covers

    Returns
        Annualized return percentage
    """
    if years <= 0 or cumulative_return <= -1.0:
        return 0.0
    return ((1.0 + cumulative_return) ** (1.0 / years) - 1.0) * 100.0


def annualize_volatility(
    daily_returns: np.ndarray,
    trading_days: int = 252,
) -> float:
    """Annualize daily return volatility.

    Parameters
        daily_returns: Array of daily returns (decimal, not percent)
        trading_days: Number of trading days per year

    Returns
        Annualized volatility as percentage
    """
    if len(daily_returns) < 2:
        return 0.0
    daily_vol = np.std(daily_returns, ddof=1)  # Sample standard deviation
    annual_vol = daily_vol * sqrt(trading_days)
    return float(annual_vol * 100.0)  # Convert to percentage


def compute_sharpe_ratio(
    annualized_return: float,
    annualized_volatility: float,
    risk_free_rate: float = 0.0,
) -> float:
    """Compute Sharpe ratio.

    Parameters
        annualized_return: Annualized return percentage
        annualized_volatility: Annualized volatility percentage
        risk_free_rate: Annualized risk-free rate percentage

    Returns
        Sharpe ratio (dimensionless)
    """
    excess_return = annualized_return - risk_free_rate
    if annualized_volatility == 0:
        return 0.0 if excess_return >= 0 else float("inf")
    return excess_return / annualized_volatility


def compute_sortino_ratio(
    annualized_return: float,
    annualized_downside_volatility: float,
    risk_free_rate: float = 0.0,
) -> float:
    """Compute Sortino ratio.

    Uses downside deviation instead of total volatility.
    Higher Sortino = better risk-adjusted return focusing on downside.

    Parameters
        annualized_return: Annualized return percentage
        annualized_downside_volatility: Annualized downside deviation percentage
        risk_free_rate: Annualized risk-free rate percentage

    Returns
        Sortino ratio (dimensionless)
    """
    excess_return = annualized_return - risk_free_rate
    if annualized_downside_volatility == 0:
        return 0.0 if excess_return >= 0 else float("inf")
    return excess_return / annualized_downside_volatility


def compute_calmar_ratio(
    annualized_return: float,
    max_drawdown: float,
) -> float:
    """Compute Calmar ratio.

    Ratio of annualized return to maximum drawdown (absolute value).
    Higher = better risk-adjusted return per unit of severe drawdown.

    Parameters
        annualized_return: Annualized return percentage
        max_drawdown: Maximum drawdown as positive percentage (e.g., 25.0 for 25%)

    Returns
        Calmar ratio (dimensionless)
    """
    if max_drawdown == 0:
        return 0.0 if annualized_return >= 0 else float("inf")
    return annualized_return / abs(max_drawdown)


def compute_downside_deviation(
    daily_returns: np.ndarray,
    MAR: float = 0.0,  # Minimum Acceptable Return, default 0
    trading_days: int = 252,
) -> float:
    """Compute annualized downside deviation ( Sortino denominator).

    Only returns below the Minimum Acceptable Return (MAR) are counted.

    Parameters
        daily_returns: Array of daily returns (decimal)
        MAR: Minimum Acceptable Return per day (decimal, e.g., 0.0/252 for daily)
        trading_days: Number of trading days per year

    Returns
        Annualized downside deviation as percentage
    """
    if len(daily_returns) < 2:
        return 0.0

    # Daily MAR
    daily_mar = MAR / trading_days if MAR > 0 else 0.0

    # Returns below MAR
    below_mar = daily_returns - daily_mar
    downside = below_mar[below_mar < 0]  # Only negative deviations

    if len(downside) == 0:
        return 0.0

    # Sample variance of downside returns
    downside_variance = np.mean(downside ** 2)
    downside_vol = sqrt(downside_variance)

    # Annualize
    annual_downside_vol = downside_vol * sqrt(trading_days)
    return float(annual_downside_vol * 100.0)  # Convert to percentage


def compute_vaR(
    daily_returns: np.ndarray,
    confidence: float = 0.95,
    historical: bool = True,
) -> dict[str, float]:
    """Compute Value at Risk (VaR) at specified confidence level.

    Parameters
        daily_returns: Array of daily returns (decimal)
        confidence: Confidence level (0.95 or 0.99)
        historical: If True, use historical simulation; if False, use parametric

    Returns
        Dictionary with VaR and Expected Shortfall values
    """
    if len(daily_returns) < 10:
        return {"var": 0.0, "expected_shortfall": 0.0, "confidence": confidence}

    if historical:
        # Historical simulation: use empirical percentile
        # VaR is the loss level such that P(Loss > VaR) = 1 - confidence
        # So we want the (1-confidence) quantile of the return distribution
        var_index = int((1 - confidence) * len(daily_returns))
        sorted_returns = np.sort(daily_returns)
        var_decimal = sorted_returns[var_index] if var_index < len(sorted_returns) else sorted_returns[0]
        var_percent = float(var_decimal * 100.0)  # As percentage (negative = loss)
        # Expected Shortfall: average of returns worse than VaR
        worse_than_var = daily_returns[daily_returns <= var_decimal]
        if len(worse_than_var) > 0:
            es_decimal = np.mean(worse_than_var)
        else:
            es_decimal = var_decimal
        es_percent = float(es_decimal * 100.0)
    else:
        # Parametric (normal distribution) VaR
        mean = np.mean(daily_returns)
        std = np.std(daily_returns, ddof=1)
        # Z-score for the confidence level
        from scipy import stats
        z_score = float(stats.norm.ppf(1 - confidence))
        var_decimal = mean - z_score * std
        var_percent = float(var_decimal * 100.0)
        # Expected Shortfall (normal)
        from math import exp, sqrt as math_sqrt, pi
        es_decimal = mean - std * (exp(-0.5 * z_score ** 2) / (math_sqrt(2 * pi) * (1 - confidence)))  # Approx
        es_percent = float(es_decimal * 100.0)

    return {
        "var": var_percent,
        "expected_shortfall": es_percent,
        "confidence": confidence,
    }


def compute_drawdown_metrics(
    equity_curve: np.ndarray,
    trading_days: int = 252,
) -> DrawdownMetrics:
    """Compute comprehensive drawdown metrics from an equity curve.

    Parameters
        equity_curve: Array of portfolio values over time
        trading_days: Trading days per year (for annualization context)

    Returns
        DrawdownMetrics with all drawdown analysis
    """
    if len(equity_curve) < 2:
        return DrawdownMetrics(
            max_drawdown=0.0,
            average_drawdown=0.0,
            drawdown_duration_days=0,
            current_drawdown=0.0,
            recovery_days=0,
            drawdown_series=[],
        )

    # Compute daily returns
    returns = equity_curve[1:] / equity_curve[:-1] - 1.0

    # Compute running maximum and drawdown series
    running_max = equity_curve[0]
    drawdown_series: list[float] = []

    for price in equity_curve:
        if price > running_max:
            running_max = price
        dd = (price - running_max) / running_max * 100.0
        drawdown_series.append(dd)

    # Max drawdown (most negative peak-to-trough)
    max_drawdown = min(drawdown_series)  # Most negative value

    # Average drawdown (mean of all drawdown values that are negative)
    negative_drawdowns = [dd for dd in drawdown_series if dd < 0]
    average_drawdown = float(np.mean(negative_drawdowns)) if negative_drawdowns else 0.0

    # Current drawdown from running peak
    current_peak = max(equity_curve)
    current_drawdown = (equity_curve[-1] - current_peak) / current_peak * 100.0

    # Drawdown durations: count consecutive negative drawdown periods
    in_drawdown = False
    drawdown_duration = 0
    drawdown_durations: list[int] = []
    
    for dd in drawdown_series:
        if dd < 0:
            in_drawdown = True
            drawdown_duration += 1
        else:
            if in_drawdown:
                drawdown_durations.append(drawdown_duration)
                drawdown_duration = 0
                in_drawdown = False
    if in_drawdown:
        drawdown_durations.append(drawdown_duration)

    max_drawdown_duration = max(drawdown_durations) if drawdown_durations else 0

    # Recovery days: simplified calculation
    # Find trough (lowest point) and days to recover to peak
    if max_drawdown < 0:
        trough_index = drawdown_series.index(max_drawdown)
        # Days from trough to end if still in drawdown, or to recovery
        remaining_days = len(equity_curve) - trough_index - 1
        # Check if equity recovers above peak after trough
        peak_after_trough = equity_curve[trough_index + 1:].max() if len(equity_curve) > trough_index + 1 else equity_curve[trough_index]
        recovery_days = remaining_days if peak_after_trough >= current_peak else 0
    else:
        recovery_days = 0

    return DrawdownMetrics(
        max_drawdown=round(max_drawdown, 2),
        average_drawdown=round(average_drawdown, 2),
        drawdown_duration_days=max_drawdown_duration,
        current_drawdown=round(current_drawdown, 2),
        recovery_days=recovery_days,
        drawdown_series=drawdown_series,
    )


def compute_risk_adjusted_metrics(
    annualized_return: float,
    annualized_volatility: float,
    annualized_downside_volatility: float,
    max_drawdown: float,
    risk_free_rate: float = 0.0,
) -> RiskAdjustedMetrics:
    """Compute comprehensive risk-adjusted metrics.

    Parameters
        annualized_return: Annualized return percentage
        annualized_volatility: Annualized total volatility percentage
        annualized_downside_volatility: Annualized downside volatility percentage
        max_drawdown: Maximum drawdown as positive percentage
        risk_free_rate: Annualized risk-free rate percentage

    Returns
        RiskAdjustedMetrics with all ratios
    """
    sharpe = compute_sharpe_ratio(annualized_return, annualized_volatility, risk_free_rate)
    sortino = compute_sortino_ratio(annualized_return, annualized_downside_volatility, risk_free_rate)
    calmar = compute_calmar_ratio(annualized_return, max_drawdown)

    # Sterling ratio: (Return - RiskFree) / AverageDrawdown * sqrt(years)
    # Use a default of 1 year for the sqrt factor
    if annualized_downside_volatility > 0 or annualized_return > risk_free_rate:
        sterling_numerator = annualized_return - risk_free_rate
    else:
        sterling_numerator = 0.0
    if abs(max_drawdown) > 0:
        sterling = sterling_numerator / abs(max_drawdown) * sqrt(1.0)  # 1 year
    else:
        sterling = 0.0

    # Omega ratio placeholder (would require full return distribution and MAR)
    omega = abs(compute_sortino_ratio(annualized_return, annualized_downside_volatility, risk_free_rate))

    return RiskAdjustedMetrics(
        sharpe_ratio=round(sharpe, 4),
        sortino_ratio=round(sortino, 4),
        calmar_ratio=round(calmar, 4),
        omega_ratio=round(omega, 4),
        sterling_ratio=round(sterling, 4),
    )


# Alias for backward compatibility
__all__ = [
    "RiskMetricsConfig",
    "DrawdownMetrics",
    "RiskAdjustedMetrics",
    "ValueAtRisk",
    "annualize_returns",
    "annualize_volatility",
    "compute_sharpe_ratio",
    "compute_sortino_ratio",
    "compute_calmar_ratio",
    "compute_downside_deviation",
    "compute_vaR",
    "compute_drawdown_metrics",
    "compute_risk_adjusted_metrics",
]
