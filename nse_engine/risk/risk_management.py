"""Risk management tools for NSE equity portfolio decision support.

Provides position sizing, drawdown guards, exit signals, and regime filters
to control downside risk and enforce timely exits - supporting the primary goal
of risk-adjusted return maximization with smaller drawdowns.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np


class RiskStatus(Enum):
    """Current risk status of a portfolio or position."""
    ACTIVE = "active"          # Normal trading, no alerts
    WARNING = "warning"        # Elevated risk, monitor closely
    CRITICAL = "critical"      # Drawdown breach, reduce exposure
    PAUSED = "paused"          # Trading halted, awaiting recovery


class ExitReason(Enum):
    """Reasons for exiting a position."""
    SUPER_TREND = "supertrend"          # Weekly SuperTrend signal
    TRAILING_STOP_15 = "trailing_stop_15"  # 15% trailing stop
    TRAILING_STOP_20 = "trailing_stop_20"  # 20% trailing stop
    DRAWDOWN_GUARD = "drawdown_guard"   # Portfolio drawdown limit reached
    REGIME_CHANGE = "regime_change"     # Market regime filter flipped
    CRASH_RULE = "crash_rule"           # NIFTY crash trigger
    IPO_EXIT = "ipo_exit"               # IPO minimum holding period reached


@dataclass
class PositionSizingConfig:
    """Configuration for position sizing and risk per trade."""
    max_portfolio_risk_percentage: float = 2.0  # Max % of capital at risk
    max_position_size_percentage: float = 10.0  # Max single position size
    max_sector_exposure: float = 25.0  # Max sector concentration
    var_confidence: float = 0.95  # VaR confidence level for position sizing
    daily_var_limit: float = 5.0  # Daily VaR limit (% of capital)
    use_kelly_fraction: bool = False  # If True, use Kelly criterion sizing
    kelly_fraction: float = 0.25  # Fraction of Kelly to use (conservative)


@dataclass
class DrawdownGuardConfig:
    """Configuration for drawdown guard / circuit breaker."""
    maximum_drawdown_pct: float = 25.0  # Maximum portfolio drawdown before halt
    reduction_drawdown_pct: float = 15.0  # Drawdown level for exposure reduction
    recovery_drawdown_pct: float = 5.0  # Drawdown must recover before re-entry
    max_drawdown_duration_days: int = 400  # Max days in drawdown before review
    drawdown_deceleration: float = 0.5  # How fast drawdown accumulates (0-1)
    auto_recovery_enabled: bool = True  # Auto-recovery when trend resumes


@dataclass
class TrailingStopConfig:
    """Configuration for trailing stop exits."""
    stop_type: str = "percentage"  # percentage, supertrend, chandelier
    trail_percent: float = 15.0  # Percentage trailing stop
    trail_percent_20: float = 20.0  # 20% alternative trailing stop
    supertrend_period: int = 10  # SuperTrend period
    supertrend_multiplier: float = 3.0  # SuperTrend multiplier
    use_atr_trail: bool = True  # Use ATR-based trailing stop
    atr_period: int = 14  # ATR period for trailing stop


@dataclass
class RegimeFilterConfig:
    """Configuration for market regime filters."""
    nifty_500_above_200_dma: bool = True  # Filter: NIFTY 500 above 200-DMA
    breadth_threshold: float = 0.40  # % of top 500 stocks above their 200-DMA
    min_breadth_for_full_exposure: float = 0.60  # % for full 100% exposure
    min_breadth_for_half_exposure: float = 0.25  # % for 50% exposure
    gold_allocation_when_low: str = "goldbees"  # Gold ETF when breadth too low
    cash_allocation_when_very_low: float = 0.0  # Cash percentage when breadth < 10%


@dataclass
class RiskManagementResult:
    """Result from risk management assessment."""
    risk_status: RiskStatus
    position_size_recommendation: float  # Recommended position size (% of capital)
    exposure_recommendation: float  # Recommended total equity exposure (%)
    exit_signals: list[ExitReason]  # Any exit signals triggered
    drawdown_pct: float  # Current portfolio drawdown (%)
    var_pct: float  # Current VaR (%)
    rationale: str  # Human-readable rationale


def compute_position_size(
    capital: float,
    entry_price: float,
    stop_loss_price: float,
    config: PositionSizingConfig,
    current_exposure: float = 0.0,
    sector_weight: float = 0.0,
) -> float:
    """Compute recommended position size based on risk parameters.

    Uses volatility-adjusted position sizing with concentration limits.

    Parameters
        capital: Available capital (Rs)
        entry_price: Entry price per share (Rs)
        stop_loss_price: Proposed stop-loss price (Rs)
        config: PositionSizingConfig
        current_exposure: Current total exposure (% of capital)
        sector_weight: Current sector weight (% of capital)

    Returns
        Recommended position size as percentage of capital (0-100)
    """
    # Compute risk per share
    risk_per_share = entry_price - stop_loss_price
    if risk_per_share <= 0:
        return 0.0  # No viable trade with positive risk

    # Risk as percentage of entry price
    risk_pct = risk_per_share / entry_price if entry_price > 0 else 0.0

    # Kelly criterion if enabled (based on win/loss ratio)
    if config.use_kelly_fraction:
        # Simplified Kelly: f = (p * b - q) / b
        # where p = win probability, b = odds received, q = lose probability
        # Using default conservative fraction
        kelly_pct = min(
            2 * risk_pct,  # Conservative estimate
            config.max_position_size_percentage,
        )
    else:
        # Fixed fraction / risk-based sizing
        # Risk a fixed % of capital per trade
        raw_size = (config.max_portfolio_risk_percentage / risk_pct) if risk_pct > 0 else 0

        # Cap at max position size
        kelly_pct = min(raw_size, config.max_position_size_percentage)

    # Apply current exposure adjustment
    available_risk = config.max_portfolio_risk_percentage - current_exposure
    if available_risk <= 0:
        return 0.0  # At max exposure already

    # Adjust for sector concentration
    adjusted_size = kelly_pct * (1 - min(sector_weight / config.max_sector_exposure, 1.0) * 0.3)

    # Final cap
    final_size = max(0, min(adjusted_size, config.max_position_size_percentage, available_risk))

    return round(final_size, 2)


def assess_drawdown_guard(
    current_peak: float,
    current_value: float,
    max_drawdown_pct: float,
    reduction_drawdown_pct: float,
    recovery_drawdown_pct: float,
    days_in_drawdown: int,
    config: DrawdownGuardConfig,
) -> RiskStatus:
    """Assess drawdown guard status and return risk status.

    Parameters
        current_peak: Peak portfolio value (Rs)
        current_value: Current portfolio value (Rs)
        max_drawdown_pct: Maximum allowed drawdown (%)
        reduction_drawdown_pct: Drawdown level for exposure reduction (%)
        recovery_drawdown_pct: Drawdown must recover to this level before re-entry (%)
        days_in_drawdown: Number of consecutive days in drawdown
        config: DrawdownGuardConfig

    Returns
        RiskStatus indicating current risk level
    """
    # Compute current drawdown
    if current_peak > 0:
        current_dd_pct = (current_peak - current_value) / current_peak * 100.0
    else:
        current_dd_pct = 0.0

    # Check maximum drawdown breach
    if current_dd_pct >= max_drawdown_pct:
        return RiskStatus.CRITICAL

    # Check reduction drawdown - reduce exposure
    if current_dd_pct >= reduction_drawdown_pct:
        # Check if max duration breached
        if days_in_drawdown >= config.max_drawdown_duration_days:
            return RiskStatus.CRITICAL
        return RiskStatus.WARNING

    # Check if below recovery level after a severe drawdown
    if current_dd_pct > recovery_drawdown_pct and days_in_drawdown > 60:
        # Portfolio is recovering but still above recovery level after 60 days
        # Check if value is moving toward peak
        if current_dd_pct < max_drawdown_pct * 0.5:
            return RiskStatus.ACTIVE  # Recovery in progress
        return RiskStatus.WARNING  # Slow recovery

    # Normal operation
    if days_in_drawdown > 0 and current_dd_pct < recovery_drawdown_pct:
        # Just recovered from drawdown - stay active but monitor
        return RiskStatus.ACTIVE

    return RiskStatus.ACTIVE


def assess_trailing_stop(
    entry_price: float,
    current_price: float,
    peak_price: float,
    config: TrailingStopConfig,
) -> tuple[float | None, ExitReason | None]:
    """Assess whether a trailing stop should be triggered.

    Parameters
        entry_price: Original entry price (Rs)
        current_price: Current market price (Rs)
        peak_price: Highest price since entry (Rs)
        config: TrailingStopConfig

    Returns
        Tuple of (trigger_price, exit_reason) - trigger_price is None if no trigger
    """
    trigger_price = None
    exit_reason = None

    if config.stop_type == "percentage":
        # Percentage trailing stop from peak
        trail_pct = config.trail_percent / 100.0
        stop_price = peak_price * (1 - trail_pct)

        if current_price <= stop_price:
            trigger_price = stop_price
            exit_reason = ExitReason.TRAILING_STOP_15

    elif config.stop_type == "supertrend":
        # SuperTrend-based exit (simplified)
        # In practice would use actual SuperTrend calculation
        atr = (peak_price - entry_price) * 0.02  # Rough ATR estimate
        trail_multiplier = config.supertrend_multiplier
        stop_price = peak_price - (trail_multiplier * atr)

        if current_price <= stop_price:
            trigger_price = stop_price
            exit_reason = ExitReason.SUPER_TREND

    elif config.stop_type == "chandelier":
        # Chandelier exit
        atr_multiple = 3.0  # Typical Chandelier multiple
        atr_estimate = (peak_price - entry_price) * 0.1 if peak_price > entry_price else 0
        stop_price = peak_price - (atr_multiple * atr_estimate)

        if current_price <= stop_price:
            trigger_price = stop_price
            exit_reason = ExitReason.TRAILING_STOP_20

    # ATR-based trailing stop if enabled
    if config.use_atr_trail and trigger_price is None:
        # Rough ATR calculation
        price_range = peak_price - entry_price
        atr_estimate = price_range * 0.1 if price_range > 0 else 0

        if config.trail_percent_20 > 0:
            trail_stop = current_price * (1 - config.trail_percent_20 / 100.0)
            if trail_stop < peak_price * 0.95:  # Only trigger if stop is below 95% of peak
                trigger_price = trail_stop
                exit_reason = ExitReason.TRAILING_STOP_20

    return trigger_price, exit_reason


def assess_regime_filter(
    nifty_500_breadth: float,  # % of NIFTY 500 stocks above their 200-DMA
    config: RegimeFilterConfig,
) -> RiskStatus:
    """Assess market regime filter and return risk status.

    Parameters
        nifty_500_breadth: Percentage of NIFTY 500 stocks above their 200-DMA
        config: RegimeFilterConfig

    Returns
        RiskStatus based on current market breadth
    """
    # Full exposure regime: sufficient breadth
    if nifty_500_breadth >= config.min_breadth_for_full_exposure:
        return RiskStatus.ACTIVE

    # Half exposure regime: moderate breadth
    if nifty_500_breadth >= config.min_breadth_for_half_exposure:
        return RiskStatus.WARNING  # Reduced exposure

    # Low exposure regime: poor breadth
    if nifty_500_breadth >= 0.10:  # Very low but not zero
        return RiskStatus.CRITICAL  # Heavy gold/cash allocation

    # Very low breadth - almost all in gold/cash
    return RiskStatus.PAUSED


def compute_portfolio_var(
    portfolio_returns: np.ndarray,
    confidence: float = 0.95,
) -> float:
    """Compute Value at Risk for a portfolio.

    Parameters
        portfolio_returns: Array of daily portfolio returns (decimal)
        confidence: Confidence level for VaR (0.95 or 0.99)

    Returns
        VaR as percentage of portfolio capital (positive number representing max loss)
    """
    if len(portfolio_returns) < 10:
        return 0.0

    # Historical simulation VaR
    sorted_returns = np.sort(portfolio_returns)
    var_index = int((1 - confidence) * len(sorted_returns))
    var_index = min(var_index, len(sorted_returns) - 1)  # Clamp

    # VaR is the loss threshold (negative return)
    var_decimal = sorted_returns[var_index]
    var_pct = abs(var_decimal) * 100.0  # As positive percentage

    return round(var_pct, 2)


def risk_management_assessment(
    capital: float,
    current_portfolio_value: float,
    peak_value: float,
    current_prices: dict[str, float],
    entry_prices: dict[str, float],
    stop_losses: dict[str, float],
    sector_weights: dict[str, float],
    nifty_500_breadth: float,
    config: Any = None,
) -> RiskManagementResult:
    """Comprehensive risk management assessment.

    Combines position sizing, drawdown guard, trailing stop, and regime filter
    assessments into a single risk status report.

    Parameters
        capital: Available trading capital (Rs)
        current_portfolio_value: Current portfolio value (Rs)
        peak_value: Peak portfolio value (Rs)
        current_prices: {symbol: current_price}
        entry_prices: {symbol: entry_price}
        stop_losses: {symbol: stop_loss_price}
        sector_weights: {sector: weight_%}
        nifty_500_breadth: % of NIFTY 500 above 200-DMA
        config: Optional config object

    Returns
        RiskManagementResult with assessment and recommendations
    """
    # Default configs
    sizing_config = PositionSizingConfig()
    dd_config = DrawdownGuardConfig()
    regime_config = RegimeFilterConfig()

    # 1. Assess drawdown guard
    days_in_dd = 0  # Would be tracked externally
    dd_status = assess_drawdown_guard(
        peak_value, current_portfolio_value,
        dd_config.maximum_drawdown_pct,
        dd_config.reduction_drawdown_pct,
        dd_config.recovery_drawdown_pct,
        days_in_dd, dd_config,
    )

    # 2. Assess regime filter
    regime_status = assess_regime_filter(nifty_500_breadth, regime_config)

    # 3. Compute current drawdown percentage
    if peak_value > 0:
        drawdown_pct = (peak_value - current_portfolio_value) / peak_value * 100.0
    else:
        drawdown_pct = 0.0

    # 4. Compute portfolio VaR (simplified)
    # In practice would use actual historical returns
    var_pct = min(drawdown_pct * 0.8, 15.0)  # Rough estimate

    # 5. Determine exit signals
    exit_signals: list[ExitReason] = []

    # Check trailing stops for each position
    for symbol in entry_prices:
        entry = entry_prices[symbol]
        current = current_prices.get(symbol, entry)
        peak = current  # Would track actual peak
        stop = stop_losses.get(symbol, entry * 0.85)

        trigger, reason = assess_trailing_stop(entry, current, peak,
                                               TrailingStopConfig())
        if reason and trigger:
            exit_signals.append(reason)

    # 6. Determine overall risk status
    # Hierarchy: CRITICAL > WARNING > PAUSED > ACTIVE
    if dd_status == RiskStatus.CRITICAL:
        risk_status = RiskStatus.CRITICAL
    elif regime_status == RiskStatus.CRITICAL:
        risk_status = RiskStatus.WARNING  # Regime warning but not DD breach
    elif regime_status == RiskStatus.PAUSED:
        risk_status = RiskStatus.WARNING
    elif dd_status == RiskStatus.WARNING:
        risk_status = RiskStatus.WARNING
    else:
        risk_status = RiskStatus.ACTIVE

    # 7. Position size recommendation
    # Simple: reduce size if in WARNING/CRITICAL state
    if risk_status == RiskStatus.CRITICAL:
        position_size_pct = 0.0  # No new positions
    elif risk_status == RiskStatus.WARNING:
        position_size_pct = sizing_config.max_portfolio_risk_percentage * 0.5
    else:
        position_size_pct = compute_position_size(
            capital,  # placeholder entry_price
            100.0,  # placeholder
            95.0,   # placeholder stop_loss
            sizing_config,
            current_exposure=abs(drawdown_pct),
            sector_weight=max(sector_weights.values()) if sector_weights else 0,
        )

    # 8. Exposure recommendation
    if dd_status == RiskStatus.CRITICAL:
        exposure_regime = 0.0  # No equity exposure
    elif regime_status == RiskStatus.PAUSED:
        exposure_regime = 10.0  # 10% in stocks, rest in gold/cash
    elif regime_status == RiskStatus.CRITICAL:
        exposure_regime = 0.0
    elif regime_status == RiskStatus.WARNING:
        exposure_regime = 50.0  # 50% exposure with reduced breadth
    else:
        exposure_regime = 100.0  # Full exposure

    # Adjust for drawdown
    if drawdown_pct > dd_config.reduction_drawdown_pct:
        exposure_regime *= 0.7  # Reduce by 30%

    exposure_recommendation = round(min(exposure_regime, 100.0), 2)

    # 8. Rationale
    rationale_parts = []
    if dd_status != RiskStatus.ACTIVE:
        rationale_parts.append(f"Drawdown at {drawdown_pct:.1f}% (limit: {dd_config.maximum_drawdown_pct}%)")
    if regime_status != RiskStatus.ACTIVE:
        rationale_parts.append(f"Market breadth at {nifty_500_breadth*100:.1f}% (threshold: {regime_config.min_breadth_for_full_exposure*100:.1f}%)")
    if exit_signals:
        rationale_parts.append(f"Exit signals: {', '.join([e.value for e in exit_signals])}")
    rationale_parts.append(f"VaR estimate: {var_pct:.1f}%")

    rationale = " | ".join(rationale_parts) if rationale_parts else "Within normal risk parameters"

    return RiskManagementResult(
        risk_status=risk_status,
        position_size_recommendation=position_size_pct,
        exposure_recommendation=exposure_recommendation,
        exit_signals=exit_signals,
        drawdown_pct=round(drawdown_pct, 2),
        var_pct=var_pct,
        rationale=rationale,
    )
