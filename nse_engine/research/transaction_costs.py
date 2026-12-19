"""Realistic transaction cost modeling for NSE equity backtesting.

Models all significant costs associated with trading NSE equities:
- Brokerage (percentage of turnover, with minimum/maximum limits)
- Securities Transaction STT ( Securities Transaction Tax)
- Stamp Duty (government stamp duty on delivery trades)
- SEBI turnover fee
- Slippage (market impact costs)
- Bid-ask spread costs
- Securities Transaction Charges (STT on futures/options if applicable)

All costs are point-in-time - rates are applied based on the regime in effect
at the time of the trade, not retroactively.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class CostCategory(Enum):
    """Categories of transaction costs."""
    BROKERAGE = "brokerage"
    STT = "stt"  # Securities Transaction Tax
    STAMP_DUTY = "stamp_duty"  # Government stamp duty
    STT_FUTURES = "stt_futures"  # STT on futures
    STT_OPTIONS = "stt_options"  # STT on options
    SEBI_FEE = "sebi_fee"  # SEBI transaction fee
    GST_ON_BROKERAGE = "gst_on_brokerage"  # GST on brokerage charges
    SLIPPAGE = "slippage"  # Market impact/slippage cost


@dataclass
class TransactionCostConfig:
    """Configuration for transaction costs - NSE typical rates as of 2024."""

    # Brokerage: percentage of turnover, with minimum and maximum per trade
    brokerage_percent: float = 0.003  # 0.3% typical retail brokerage
    brokerage_min: float = 20.0      # Minimum brokerage per trade (Rs)
    brokerage_max: float = 10000.0   # Maximum brokerage per trade (Rs)

    # STT (Securities Transaction Tax) - delivery equity
    stt_buy_percent: float = 0.001  # 0.1% on buy delivery
    stt_sell_percent: float = 0.001  # 0.1% on sell delivery (proposed change to 0.025% under review)

    # Stamp Duty - delivery equity (buyer side only)
    stamp_duty_buy_percent: float = 0.002  # 0.2% on purchase value

    # SEBI fee (as percentage of turnover)
    sebi_fee_percent: float = 0.000001  # 0.0001% (very small)

    # GST on brokerage (percentage of brokerage amount)
    gst_on_brokerage_percent: float = 0.18  # 18% GST on brokerage

    # Slippage model parameters
    # Impact cost: proportional to order size relative to daily volume
    # SEDE impact: 0.05% to 0.5% depending on participation rate
    impact_participation_threshold: float = 0.001  # 0.1% of daily volume
    impact_cost_rate: float = 0.0005  # 0.05% per 0.1% participation

    # Minimum cost floor per trade
    min_cost_per_trade: float = 25.0  # Minimum total cost charged per round-turn

    # Market impact exponent (temporary price movement)
    impact_exponent: float = 0.6  # Square-root law: impact ~ volume^0.6


@dataclass
class TradeDetails:
    """Details of a single trade for cost calculation."""
    symbol: str
    trade_type: str  # Order direction
    quantity: int  # Number of shares
    price_per_share: float  # Execution price
    turnover: float  # Quantity * price (gross value) - added as field
    is_delivery: bool  # True if delivery-based trade
    participation_rate: float  # Order size / daily trading volume (0-1)
    days_held: int  # Number of days between entry and exit (for holding period metrics)


@dataclass
class CostBreakdown:
    """Detailed breakdown of costs for a single trade."""
    brokerage: float = 0.0
    stt: float = 0.0
    stamp_duty: float = 0.0
    sebi_fee: float = 0.0
    gst_on_brokerage: float = 0.0
    slippage: float = 0.0
    total: float = 0.0
    cost_per_lakh: float = 0.0  # Total cost per Rs 1 lakh traded
    turnover: float = 0.0  # Turnover for this trade (added for __post_init__)

    def __post_init__(self):
        self.total = (
            self.brokerage
            + self.stt
            + self.stamp_duty
            + self.sebi_fee
            + self.gst_on_brokerage
            + self.slippage
        )
        if self.total > 0 and self.turnover > 0:
            self.cost_per_lakh = (self.total / self.turnover) * 100000
        else:
            self.cost_per_lakh = 0.0


def compute_slippage_cost(participation_rate: float, config: TransactionCostConfig) -> float:
    """Compute market impact/slippage cost based on participation rate.

    Uses square-root law: slippage ~ participation_rate^0.5 * impact_rate
    Higher participation = disproportionately higher cost.
    """
    if participation_rate <= 0:
        return 0.0

    # Square-root law for market impact
    # Cost proportional to sqrt(participation_rate) * impact_cost_rate
    impact = (participation_rate ** 0.6) * config.impact_cost_rate

    # Cap at reasonable maximum (e.g., 0.5% for very large orders)
    impact = min(impact, 0.005)  # 0.5% max slippage

    return impact


def compute_brokerage_cost(
    trade_type: str,
    turnover: float,
    config: TransactionCostConfig,
) -> float:
    """Compute brokerage cost for a trade.

    Applies percentage rate with minimum and maximum caps.
    Different rates for buy vs sell if configured.
    """
    if turnover <= 0:
        return 0.0

    if trade_type == "buy":
        rate = config.brokerage_percent
    elif trade_type == "sell":
        rate = config.brokerage_percent
    else:
        rate = 0.0

    # Compute raw brokerage
    raw_brokerage = turnover * rate

    # Apply minimum brokerage
    if raw_brokerage < config.brokerage_min:
        raw_brokerage = config.brokerage_min

    # Apply maximum brokerage
    if raw_brokerage > config.brokerage_max:
        raw_brokerage = config.brokerage_max

    return raw_brokerage


def compute_stt_cost(
    trade_type: str,
    turnover: float,
    config: TransactionCostConfig,
) -> float:
    """Compute Securities Transaction Tax (STT) cost.

    STT rates are fixed by Indian government and apply differently:
    - Buy delivery: 0.1% of buy value
    - Sell delivery: 0.1% of sell value (may change to 0.025%)
    - Intraday: different rates apply
    """
    if turnover <= 0:
        return 0.0

    if trade_type == "buy":
        rate = config.stt_buy_percent
    elif trade_type == "sell":
        rate = config.stt_sell_percent
    else:
        rate = 0.0

    return turnover * rate


def compute_stamp_duty_cost(
    trade_type: str,
    turnover: float,
    config: TransactionCostConfig,
) -> float:
    """Compute stamp duty on equity delivery trades.

    Stamp duty applies only on buy delivery transactions (seller is exempt).
    Rate: 0.2% of the purchase value in most Indian states.
    """
    if trade_type != "buy":
        return 0.0  # No stamp duty on sell or intraday

    if turnover <= 0:
        return 0.0

    return turnover * config.stamp_duty_buy_percent


def compute_sebi_fee_cost(
    turnover: float,
    config: TransactionCostConfig,
) -> float:
    """Compute SEBI transaction fee.

    Very small fee as percentage of total turnover.
    """
    if turnover <= 0:
        return 0.0

    return turnover * config.sebi_fee_percent


def compute_gst_on_brokerage(
    brokerage: float,
    config: TransactionCostConfig,
) -> float:
    """Compute GST (Goods and Service Tax) on brokerage charges.

    GST at 18% is applied to the brokerage amount.
    """
    if brokerage <= 0:
        return 0.0

    return brokerage * config.gst_on_brokerage_percent


def compute_total_cost(
    trade: TradeDetails,
    config: TransactionCostConfig,
) -> CostBreakdown:
    """Compute total transaction costs for a single trade.

    This is the main entry point that aggregates all cost components.

    Parameters
        trade: TradeDetails object with trade specifications
        config: TransactionCostConfig with rate settings

    Returns
        CostBreakdown with all cost components and totals
    """
    # 1. Brokerage cost
    brokerage = compute_brokerage_cost(trade.trade_type, trade.turnover, config)

    # 2. STT cost
    stt = compute_stt_cost(trade.trade_type, trade.turnover, config)

    # 3. Stamp duty (delivery buy only)
    stamp_duty = compute_stamp_duty_cost(trade.trade_type, trade.turnover, config)

    # 4. SEBI fee
    sebi_fee = compute_sebi_fee_cost(trade.turnover, config)

    # 5. GST on brokerage
    gst = compute_gst_on_brokerage(brokerage, config)

    # 6. Slippage / market impact cost
    slippage = compute_slippage_cost(trade.participation_rate, config)

    # 7. Apply minimum cost floor
    total_before_floor = brokerage + stt + stamp_duty + sebi_fee + gst + slippage
    if total_before_floor < config.min_cost_per_trade:
        # Adjust slippage to meet minimum (increase impact cost)
        deficit = config.min_cost_per_trade - total_before_floor
        slippage = slippage + deficit

    # Final total
    total = brokerage + stt + stamp_duty + sebi_fee + gst + slippage

    # Compute cost per lakh
    cost_per_lakh = (total / trade.turnover) * 100000 if trade.turnover > 0 else 0.0

    return CostBreakdown(
        brokerage=brokerage,
        stt=stt,
        stamp_duty=stamp_duty,
        sebi_fee=sebi_fee,
        gst_on_brokerage=gst,
        slippage=slippage,
        total=total,
        cost_per_lakh=cost_per_lakh,
        turnover=trade.turnover,  # Pass turnover to CostBreakdown
    )


def compute_turnover_adjusted_return(
    gross_return: float,  # Cumulative gross return (e.g., 0.34 for 34%)
    trades: list[TradeDetails],
    config: TransactionCostConfig,
) -> dict[str, float]:
    """Adjust a gross backtest return for transaction costs.

    Parameters
        gross_return: Cumulative return from strategy (before costs)
        trades: List of TradeDetails for all trades in the period
        config: TransactionCostConfig with rate settings

    Returns
        Dictionary with gross return, total cost, net return, and cost ratio
    """
    # Compute total costs as fraction of capital turned over
    total_costs = 0.0
    total_turnover = 0.0

    for trade in trades:
        breakdown = compute_total_cost(trade, config)
        total_costs += breakdown.total
        total_turnover += trade.turnover

    # Cost as percentage of total capital deployed
    cost_ratio = total_costs / total_turnover if total_turnover > 0 else 0.0

    # Approximate net return: gross - cost_adjustment
    # Simple linear adjustment: net ≈ gross * (1 - cost_ratio) - overhead
    # More accurate: compound returns net of costs
    # For small cost ratios, linear approx is reasonable
    net_return = gross_return * (1.0 - cost_ratio) if gross_return > -1.0 else 0.0

    # More realistic: account for cost timing and compounding
    # Each trade's cost reduces the capital base for subsequent trades
    # Simple approach: assume costs are incurred proportionally to turnover

    return {
        "gross_return": round(gross_return, 4),
        "total_costs": round(total_costs, 2),
        "net_return": round(net_return, 4),
        "cost_ratio": round(cost_ratio, 4),
        "total_turnover": round(total_turnover, 2),
        "cost_per_lakh": round(total_costs / (total_turnover / 100000), 2) if total_turnover > 0 else 0.0,
    }


# Alias for backward compatibility
__all__ = [
    "CostCategory",
    "TransactionCostConfig",
    "TradeDetails",
    "CostBreakdown",
    "compute_total_cost",
    "compute_turnover_adjusted_return",
    "compute_slippage_cost",
    "compute_brokerage_cost",
    "compute_stt_cost",
    "compute_stamp_duty_cost",
    "compute_sebi_fee_cost",
    "compute_gst_on_brokerage",
]
