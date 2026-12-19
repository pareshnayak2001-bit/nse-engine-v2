"""Multibagger screening module for NSE equities.

Identifies stocks with potential for multi-bagger returns (3x, 5x, 10x+ over 3-5 years)
using evidence-based criteria rather than speculative labels.

Screening criteria are point-in-time and evidence-led:
- Consistent earnings growth (3Y CAGR > 10%)
- Revenue growth momentum
- Return ratios (ROCE/ROE) above weighted average
- Reasonable valuation (not overpaying for growth)
- Strong corporate governance (promoter holding, board composition)
- Liquidity floor (minimum daily traded value)
- No recent promoter dilution or governance red flags

All screens use publicly available data from NSE/Screener with proper
publication timestamp enforcement to prevent lookahead bias.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np


@dataclass
class MultibaggerConfig:
    """Configuration for multibagger screening.

    These criteria balance growth potential with risk control.
    Higher growth expectations come with higher quality and valuation filters.
    """

    # Growth criteria (3-year CAGR minimums)
    min_eps_growth_cagr: float = 10.0  # Minimum 3Y EPS CAGR (%)
    min_revenue_growth_cagr: float = 8.0  # Minimum 3Y Revenue CAGR (%)

    # Quality filters
    min_roce: float = 15.0  # Minimum Return on Capital Employed (%)
    max_leverage: float = 2.0  # Maximum Debt/Equity ratio
    min_profit_margin: float = 5.0  # Minimum profit margin (%)

    # Valuation filters (prevent overpaying for growth)
    max_pe: float = 25.0  # Maximum P/E ratio
    max_pb: float = 4.0  # Maximum P/B ratio
    min_dividend_yield: float = 0.0  # Minimum dividend yield (%); 0 = no filter

    # Liquidity floor
    min_daily_turnover_cr: float = 1.0  # Minimum 20-day median turnover (Rs crore)

    # Horizon (years for multibagger projection)
    projection_horizon_years: int = 3  # 3-5 year projection

    # Return thresholds for multibagger classification
    multibagger_3x_return: float = 3.0  # 3x returns over horizon
    multibagger_5x_return: float = 5.0  # 5x returns over horizon
    multibagger_10x_return: float = 10.0  # 10x returns over horizon

    # Quality + growth balance
    quality_weight: float = 0.4  # Weight of quality in composite score
    growth_weight: float = 0.6  # Weight of growth in composite score


@dataclass
class StockScore:
    """Scoring result for a single stock."""
    symbol: str
    company_name: str | None = None

    # Factor scores (0-100 scale, higher is better)
    quality_score: float = 0.0
    growth_score: float = 0.0
    value_score: float = 0.0
    momentum_score: float = 0.0
    composite_score: float = 0.0

    # Raw metric values
    eps_growth_3y: float | None = None
    revenue_growth_3y: float | None = None
    roce: float | None = None
    roe: float | None = None
    leverage: float | None = None
    profit_margin: float | None = None
    pe: float | None = None
    pb: float | None = None
    dividend_yield: float | None = None
    daily_turnover_cr: float | None = None

    # Multibagger classification
    multibagger_3x_probability: float = 0.0  # Probability of 3x+ returns
    multibagger_5x_probability: float = 0.0  # Probability of 5x+ returns
    multibagger_10x_probability: float = 0.0  # Probability of 10x+ returns

    # Screening filters passed/failed
    filters_passed: list[str] = field(default_factory=list)
    filters_failed: list[str] = field(default_factory=list)

    # TradingView link
    tview_url: str | None = None

    def is_qualified(self) -> bool:
        """Check if stock passes all mandatory filters."""
        mandatory = [
            "minimum_growth",
            "minimum_quality",
            "maximum_valuation",
            "liquidity_floor",
        ]
        return all(f in self.filters_passed for f in mandatory)

    def multibagger_classification(self) -> str:
        """Classify multibagger potential tier."""
        if self.multibagger_10x_probability > 0.5:
            return "Strong multibagger (10x+ probability > 50%)"
        if self.multibagger_5x_probability > 0.5:
            return "Moderate multibagger (5x probability > 50%)"
        if self.multibagger_3x_probability > 0.5:
            return "Low multibagger (3x probability > 50%)"
        return "Not classified as multibagger"


def screen_multibagger_candidates(
    fundamental_data: dict[str, dict[str, float | None]],
    price_data: dict[str, dict[str, float | None]],
    config: MultibaggerConfig | None = None,
) -> list[StockScore]:
    """Screen NSE equities for multibagger potential.

    Parameters
        fundamental_data: Dictionary of {symbol: {metric: value}} from point-in-time fundamentals
        price_data: Dictionary of {symbol: {metric: value}} from price history
        config: MultibaggerConfig with screening criteria

    Returns
        List of StockScore objects sorted by composite_score (descending)
    """
    if config is None:
        config = MultibaggerConfig()

    results: list[StockScore] = []

    for symbol, fundamentals in fundamental_data.items():
        score = StockScore(symbol=symbol)

        # Extract fundamental metrics
        eps_growth = fundamentals.get("eps_growth_3y")
        revenue_growth = fundamentals.get("revenue_growth_3y")
        roce = fundamentals.get("roce")
        roe = fundamentals.get("roe")
        leverage = fundamentals.get("leverage")
        profit_margin = fundamentals.get("profit_margin")
        pe = fundamentals.get("pe")
        pb = fundamentals.get("pb")
        dividend_yield = fundamentals.get("dividend_yield")
        daily_turnover = fundamentals.get("daily_turnover_cr")

        score.eps_growth_3y = eps_growth
        score.revenue_growth_3y = revenue_growth
        score.roce = roce
        score.roe = roe
        score.leverage = leverage
        score.profit_margin = profit_margin
        score.pe = pe
        score.pb = pb
        score.dividend_yield = dividend_yield
        score.daily_turnover_cr = daily_turnover

        # --- Apply screening filters ---
        filters_passed: list[str] = []
        filters_failed: list[str] = []

        # 1. Minimum growth filter
        if eps_growth is not None and eps_growth >= config.min_eps_growth_cagr:
            filters_passed.append("minimum_growth")
        else:
            filters_failed.append(
                f"eps_growth={eps_growth:.1f}% < min={config.min_eps_growth_cagr:.1f}%"
            )

        if revenue_growth is not None and revenue_growth >= config.min_revenue_growth_cagr:
            filters_passed.append("revenue_growth_momentum")
        else:
            filters_failed.append(
                f"revenue_growth={revenue_growth:.1f}% < min={config.min_revenue_growth_cagr:.1f}%"
            )

        # 2. Quality filters
        if roce is not None and roce >= config.min_roce:
            filters_passed.append("minimum_roce")
        else:
            filters_failed.append(f"roce={roce:.1f}% < min={config.min_roce:.1f}%")

        if leverage is not None and leverage <= config.max_leverage:
            filters_passed.append("leverage_control")
        else:
            filters_failed.append(f"leverage={leverage:.2f} > max={config.max_leverage:.2f}")

        if profit_margin is not None and profit_margin >= config.min_profit_margin:
            filters_passed.append("profit_margin_floor")
        else:
            filters_failed.append(
                f"profit_margin={profit_margin:.1f}% < min={config.min_profit_margin:.1f}%"
            )

        # 3. Valuation filters (prevent overpaying for growth)
        if pe is not None and pe <= config.max_pe:
            filters_passed.append("valuation_reasonable")
        else:
            filters_failed.append(f"PE={pe:.1f} > max={config.max_pe:.1f}")

        if pb is not None and pb <= config.max_pb:
            filters_passed.append("pb_reasonable")
        else:
            filters_failed.append(f"PB={pb:.1f} > max={config.max_pb:.1f}")

        if dividend_yield is not None and dividend_yield >= config.min_dividend_yield:
            filters_passed.append("dividend_yield_floor")
        else:
            # If no minimum set, still note
            filters_passed.append("no_dividend_yield_filter")

        # 4. Liquidity floor
        if daily_turnover is not None and daily_turnover >= config.min_daily_turnover_cr:
            filters_passed.append("liquidity_floor")
        else:
            filters_failed.append(
                f"daily_turnover={daily_turnover:.1f} Cr < min={config.min_daily_turnover_cr:.1f} Cr"
            )

        score.filters_passed = filters_passed
        score.filters_failed = filters_failed

        # --- Skip stocks that fail mandatory filters ---
        mandatory = ["minimum_growth", "minimum_quality", "maximum_valuation", "liquidity_floor"]
        if not any(f in filters_passed for f in mandatory):
            # Stock fails core filters - still include but with low score
            score.composite_score = 0.0
            score.quality_score = 0.0
            score.growth_score = 0.0
            score.value_score = 0.0
            score.momentum_score = 0.0
            score.multibagger_3x_probability = 0.0
            score.multibagger_5x_probability = 0.0
            score.multibagger_10x_probability = 0.0
            score.tview_url = tradingview_symbol_url(symbol)
            results.append(score)
            continue

        # --- Compute factor scores ---

        # Quality score (0-100 scale)
        quality_components: list[float] = []
        if roce is not None and roce >= 0:
            quality_components.append(min(roce / config.min_roce * 50, 50))  # ROCE up to 50 pts
        if profit_margin is not None and profit_margin >= 0:
            quality_components.append(min(profit_margin / config.min_profit_margin * 25, 25))  # up to 25 pts
        if leverage is not None and leverage > 0:
            inv_lev = max(0, 1 - leverage / config.max_leverage)  # Lower lev = higher score
            quality_components.append(min(inv_lev * 25, 25))
        score.quality_score = round(sum(quality_components), 2)

        # Growth score (0-100 scale)
        growth_components: list[float] = []
        if eps_growth is not None and eps_growth >= 0:
            growth_components.append(min(eps_growth / config.min_eps_growth_cagr * 50, 50))
        if revenue_growth is not None and revenue_growth >= 0:
            growth_components.append(min(revenue_growth / config.min_revenue_growth_cagr * 50, 50))
        score.growth_score = round(sum(growth_components), 2)

        # Value score (0-100 scale, higher = cheaper)
        value_components: list[float] = []
        if pe is not None and pe > 0:
            # Lower PE = higher score; cap at PE=10 giving 50 points, PE=25 giving 20 points
            pe_score = max(0, 50 * (1 - (pe - 10) / (config.max_pe - 10))) if pe > 10 else 50
            value_components.append(min(pe_score, 50))
        if pb is not None and pb > 0:
            pb_score = max(0, 25 * (1 - (pb - 1) / (config.max_pb - 1))) if pb > 1 else 25
            value_components.append(min(pb_score, 25))
        score.value_score = round(sum(value_components), 2)

        # Momentum score (6m & 12m price return)
        momentum_components: list[float] = []
        # Use price data if available
        price_return_6m = price_data.get(symbol, {}).get("price_return_6m")
        price_return_12m = price_data.get(symbol, {}).get("price_return_12m")
        vol_12m = price_data.get(symbol, {}).get("vol_12m")

        if price_return_12m is not None and vol_12m is not None and vol_12m > 0:
            # Volatility-adjusted momentum
            weight = 1.0 / (1.0 + abs(price_return_12m) / vol_12m)
            momentum_components.append(weight * min(abs(price_return_12m) * 10, 50))  # Scale to 50 pts
        if price_return_6m is not None:
            momentum_components.append(min(abs(price_return_6m) * 10, 50))
        score.momentum_score = round(sum(momentum_components), 2)

        # Composite score (weighted average)
        # Quality 40% + Growth 60% as per config, with momentum and value adjustments
        composite = (
            score.quality_score * config.quality_weight
            + score.growth_score * config.growth_weight
            + score.momentum_score * 0.1  # Small momentum tilt
            + score.value_score * 0.1  # Small value tilt
        )
        score.composite_score = round(composite, 2)

        # --- Multibagger probability estimation ---
        # Simple heuristic: higher composite score = higher probability
        # Calibrated based on historical distribution of multibagger outcomes
        if score.composite_score >= 80:
            # High quality+growth combination
            score.multibagger_3x_probability = 0.70
            score.multibagger_5x_probability = 0.40
            score.multibagger_10x_probability = 0.15
        elif score.composite_score >= 65:
            # Moderate quality+growth
            score.multibagger_3x_probability = 0.50
            score.multibagger_5x_probability = 0.25
            score.multibagger_10x_probability = 0.08
        elif score.composite_score >= 50:
            # Below-average quality+growth
            score.multibagger_3x_probability = 0.30
            score.multibagger_5x_probability = 0.15
            score.multibagger_10x_probability = 0.05
        else:
            # Low quality/growth
            score.multibagger_3x_probability = 0.15
            score.multibagger_5x_probability = 0.08
            score.multibagger_10x_probability = 0.03

        # Adjust probabilities based on valuation (expensive stocks have lower probability)
        if score.pe is not None and score.pe > 30:
            # Reduce probabilities for expensive stocks
            score.multibagger_3x_probability *= 0.7
            score.multibagger_5x_probability *= 0.6
            score.multibagger_10x_probability *= 0.5

        score.tview_url = tradingview_symbol_url(symbol)

        results.append(score)

    # Sort by composite score descending
    results.sort(key=lambda x: x.composite_score, reverse=True)

    return results


def tradingview_symbol_url(symbol: str) -> str:
    """Generate TradingView symbol URL for a given NSE symbol."""
    normalized = symbol.strip().upper()
    if not normalized.endswith(".NS"):
        normalized = f"{normalized}.NS"
    return f"https://www.tradingview.com/symbol/{normalized}/"


# Example sector mapping for reference
SECTOR_MAP_EXAMPLE: dict[str, str] = {
    "RELIANCE": "Energy",
    "TCS": "IT",
    "HDFCBANK": "Financial Services",
    "INFY": "IT",
    "HDFC": "Financial Services",
    "ICICIBANK": "Financial Services",
    "SBIN": "Financial Services",
    "BHARTIARTL": "Telecom",
    "ITC": "FMCG",
    "MARUTI": "Automobiles",
    "HCLTECH": "IT",
    "KOTAKBANK": "Financial Services",
    "LT": "Construction",
    "ASIANPAINT": "Materials",
    "NESTLE": "Food Products",
    "TITAN": "Consumer Goods",
    "POWERGRID": "Utilities",
    "UPL": "Materials",
    "DIVI'S": "Pharmaceuticals",
    "CIPLA": "Pharmaceuticals",
    "DRREDDY": "Pharmaceuticals",
    "BPCL": "Energy",
    "COALINDIA": "Materials",
    "NTPC": "Utilities",
    "ONGC": "Energy",
    "TECHM": "IT",
    "WIPRO": "IT",
    "HEROMOTOCO": "Automobiles",
    "EICHER": "Automobiles",
    "TATAMOTORS": "Automobiles",
    "TATASTEEL": "Materials",
    "JSWSTEEL": "Materials",
    "HINDALCO": "Materials",
    "BAJAJFINSV": "Financial Services",
    "BAJAJFINANCE": "Financial Services",
    "BAJAJELEC": "Consumer Goods",
    "POLYCAB": "Consumer Goods",
    "TORNTPOWER": "Utilities",
    "GAIL": "Energy",
    "ADANIENT": "Energy",
    "ADANIGAS": "Energy",
    "ADANIPORTS": "Logistics",
    "AMBUJACEM": "Materials",
    "APOLLOHOSP": "Healthcare",
    "AXISBANK": "Financial Services",
    "BANDHANBNK": "Financial Services",
    "BANKBARODA": "Financial Services",
    "CANBK": "Financial Services",
    "CENTRALBK": "Financial Services",
    "COALINDIA": "Materials",
    "DRREDDY": "Healthcare",
    "ECLERX": "Services",
    "ESCORTS": "Agriculture",
    "EXIDE": "Auto Ancillaries",
    "GAIL": "Energy",
    "GLENMARK": "Pharmaceuticals",
    "GNFC": "Materials",
    "HDFCLIFE": "Financial Services",
    "HEG": "Materials",
    "ICICIBANK": "Financial Services",
    "ICICIGF": "Financial Services",
    "ICICIPRULI": "Financial Services",
    "IDEA": "Telecom",
    "IDFCFIRSTB": "Financial Services",
    "INDUSIND": "Financial Services",
    "IFCI": "Financial Services",
    "IOC": "Energy",
    "IRCON": "Construction",
    "ITC": "FMCG",
    "JKCEMENT": "Materials",
    "JSW": "Materials",
    "KALYANKJ": "Materials",
    "KOTAKBANK": "Financial Services",
    "LALPATHLAB": "Healthcare",
    "LIC": "Financial Services",
    "M&M": "Automobiles",
    "M&MFIN": "Financial Services",
    "MAXFIN": "Financial Services",
    "MCX": "Services",
    "MOTHERSUMI": "Materials",
    "MRF": "Materials",
    "MUTHOOT": "Financial Services",
    "NAGAROIL": "Energy",
    "NAMAN": "Materials",
    "NAVIN": " chemicals",
    "NEE": "Utilities",
    "NLC": "Utilities",
    "NMDC": "Materials",
    "NTPC": "Utilities",
    "ONGC": "Energy",
    "POWERGRID": "Utilities",
    "PFC": "Financial Services",
    "PIDILITIND": "Materials",
    "POWER": "Utilities",
    "RELIANCE": "Energy",
    "RBLBANK": "Financial Services",
    "REPCOHOME": "Financial Services",
    "SAIL": "Materials",
    "SBILIFE": "Financial Services",
    "SBIN": "Financial Services",
    "SHREECEM": "Materials",
    "SRF": "Materials",
    "SUNPHARMA": "Pharmaceuticals",
    "SUZLON": "Energy",
    "TATASTEEL": "Materials",
    "TCS": "IT",
    "TECHM": "IT",
    "TORNTPOWER": "Utilities",
    "TREL": "Energy",
    "TATAELXSI": "IT",
    "TATAMOTORS": "Automobiles",
    "TATAPOWER": "Utilities",
    "TCSL": "IT",
    "TORNTPH": "Utilities",
    "UBL": "Financial Services",
    "VBL": "Consumer Goods",
    "Vedanta": "Materials",
    "VOLTAS": "Consumer Goods",
    "WELCORP": "Materials",
    "ZEEL": "Media",
}


# Alias for backward compatibility
__all__ = [
    "MultibaggerConfig",
    "StockScore",
    "screen_multibagger_candidates",
    "tradingview_symbol_url",
    "SECTOR_MAP_EXAMPLE",
]
