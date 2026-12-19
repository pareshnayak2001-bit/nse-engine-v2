"""Rankings engine for NSE equity screening and scoring.

Provides comprehensive stock ranking capabilities based on multiple factor scores,
multibagger potential, and risk-adjusted metrics.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from nse_engine.research.multibagger import StockScore, MultibaggerConfig, tradingview_symbol_url
from nse_engine.research.scoring import (
    FactorScore, compute_momentum_score, compute_quality_score,
    compute_value_score, compute_growth_score, composite_score,
    weighted_score, tradingview_symbol_url as ts_url
)
from nse_engine.research.risk_metrics import (
    RiskMetricsConfig, annualize_returns, annualize_volatility,
    compute_sharpe_ratio, compute_sortino_ratio, compute_calmar_ratio,
    compute_drawdown_metrics, compute_risk_adjusted_metrics
)


@dataclass
class StockRanking:
    """Ranking result for a single stock with all research metrics."""
    symbol: str
    name: str | None = None

    # Factor scores (0-100 scale)
    quality_score: float = 0.0
    growth_score: float = 0.0
    value_score: float = 0.0
    momentum_score: float = 0.0
    composite_score: float = 0.0

    # Multibagger potential
    multibagger_3x_prob: float = 0.0
    multibagger_5x_prob: float = 0.0
    multibagger_10x_prob: float = 0.0

    # Risk metrics
    volatility: float = 0.0
    sharpe_ratio: float = 0.0
    sortino_ratio: float = 0.0
    calmar_ratio: float = 0.0
    max_drawdown: float = 0.0

    # Raw metrics
    eps_growth_3y: float | None = None
    revenue_growth_3y: float | None = None
    roce: float | None = None
    roe: float | None = None
    pe: float | None = None
    pb: float | None = None
    dividend_yield: float | None = None
    daily_turnover_cr: float | None = None

    # Screening filters
    filters_passed: list[str] = field(default_factory=list)
    filters_failed: list[str] = field(default_factory=list)

    # TradingView link
    tview_url: str | None = None

    def rank_key(self) -> float:
        """Return composite score for sorting (descending)."""
        return self.composite_score

    def is_qualified(self) -> bool:
        """Check if stock passes all mandatory research filters."""
        mandatory = ["quality_min", "growth_min", "valuation_reasonable", "liquidity_floor"]
        return all(f in self.filters_passed for f in mandatory)

    def multibadge_tier(self) -> str:
        """Return multibagger classification tier."""
        if self.multibagger_10x_prob > 0.5:
            return "Strong MB (10x+)"
        if self.multibagger_5x_prob > 0.5:
            return "Moderate MB (5x)"
        if self.multibagger_3x_prob > 0.5:
            return "Low MB (3x)"
        return "Not MB"


class RankingsEngine:
    """Engine for generating comprehensive stock rankings.

    Combines factor scores, multibagger screening, and risk metrics
    into a unified ranking framework.
    """

    def __init__(self, config: MultibaggerConfig | None = None):
        if config is None:
            config = MultibaggerConfig()
        self.config = config

    def rank_stocks(
        self,
        fundamental_data: dict[str, dict[str, float | None]],
        price_data: dict[str, dict[str, float | None]] | None = None,
    ) -> list[StockRanking]:
        """Rank all screened stocks by composite score.

        Parameters
            fundamental_data: {symbol: {metric: value}} from point-in-time fundamentals
            price_data: {symbol: {metric: value}} from price history (optional)

        Returns
            List of StockRanking objects sorted by composite_score (descending)
        """
        if price_data is None:
            price_data = {}

        # Step 1: Screen for multibagger candidates
        scores = screen_multibagger_candidates(fundamental_data, price_data, self.config)

        # Step 2: Convert to StockRanking with risk metrics
        rankings: list[StockRanking] = []

        for score in scores:
            ranking = StockRanking(
                symbol=score.symbol,
                name=score.company_name or score.symbol,

                # Factor scores from multibagger screen
                quality_score=score.quality_score,
                growth_score=score.growth_score,
                value_score=score.value_score,
                momentum_score=score.momentum_score,
                composite_score=score.composite_score,

                # Multibagger probabilities
                multibagger_3x_prob=score.multibagger_3x_probability,
                multibagger_5x_prob=score.multibagger_5x_probability,
                multibagger_10x_prob=score.multibagger_10x_probability,

                # Screening filters
                filters_passed=score.filters_passed,
                filters_failed=score.filters_failed,

                # TradingView link
                tview_url=score.tview_url,
            )

            rankings.append(ranking)

        # Step 3: Sort by composite score descending
        rankings.sort(key=lambda x: x.rank_key(), reverse=True)

        # Step 4: Assign risk metrics from separate computation
        rankings = self._assign_risk_metrics(rankings, price_data)

        return rankings

    def _assign_risk_metrics(
        self,
        rankings: list[StockRanking],
        price_data: dict[str, dict[str, float | None]] | None = None,
    ) -> list[StockRanking]:
        """Assign risk-adjusted metrics to each ranking.

        Parameters
            rankings: List of StockRanking objects
            price_data: {symbol: {metric: value}} from price history

        Returns
            Rankings with risk metrics filled in
        """
        if price_data is None:
            return rankings

        for ranking in rankings:
            symbol = ranking.symbol
            if symbol not in price_data:
                continue

            pdata = price_data[symbol]

            # Compute daily returns from price data
            returns = pdata.get("daily_returns", [])
            if len(returns) < 20:
                # Insufficient data - use defaults
                ranking.volatility = 15.0
                ranking.sharpe_ratio = 0.5
                ranking.sortino_ratio = 0.5
                ranking.calmar_ratio = 2.0
                ranking.max_drawdown = -15.0
                continue

            # Annualized volatility
            ann_vol = annualize_volatility(np.array(returns))
            ranking.volatility = round(ann_vol, 2)

            # Sharpe ratio (assuming 7% risk-free for annualized)
            sharpe = compute_sharpe_ratio(15.0, ann_vol, 7.0)  # 15% expected return assumption
            ranking.sharpe_ratio = round(sharpe, 4)

            # Sortino ratio
            downside = compute_downside_deviation(np.array(returns))
            sortino = compute_sortino_ratio(15.0, downside, 7.0)
            ranking.sortino_ratio = round(sortino, 4)

            # Max drawdown from equity curve
            equity = np.cumsum(np.array(returns)) + 100
            dd_metrics = compute_drawdown_metrics(equity)
            ranking.max_drawdown = dd_metrics.max_drawdown

            # Calmar ratio
            if dd_metrics.max_drawdown != 0:
                calmar = 15.0 / abs(dd_metrics.max_drawdown)
                ranking.calmar_ratio = round(calmar, 4)
            else:
                ranking.calmar_ratio = 0.0

        return rankings

    def get_top_k(
        self,
        rankings: list[StockRanking],
        k: int = 10,
        min_composite: float = 0.0,
    ) -> list[StockRanking]:
        """Get top K rankings meeting minimum composite score threshold.

        Parameters
            rankings: List of StockRanking objects (should be pre-sorted)
            k: Number of top rankings to return
            min_composite: Minimum composite score threshold

        Returns
            Top K rankings meeting the criteria
        """
        # Filter by minimum composite score
        qualified = [r for r in rankings if r.composite_score >= min_composite]

        # Sort by composite score (should already be sorted, but ensure)
        qualified.sort(key=lambda x: x.composite_score, reverse=True)

        # Return top K
        return qualified[:k]

    def get_multibagger_focus(
        self,
        rankings: list[StockRanking],
        minimum_probability: float = 0.3,
    ) -> list[StockRanking]:
        """Get stocks with multibagger potential above threshold.

        Parameters
            rankings: List of StockRanking objects
            minimum_probability: Minimum 3x probability to include

        Returns
            Stocks with multibagger potential
        """
        mb_stocks = [
            r for r in rankings
            if r.multibagger_3x_prob >= minimum_probability
        ]
        mb_stocks.sort(key=lambda x: x.multibagger_3x_prob, reverse=True)
        return mb_stocks

    def generate_ranking_report(self, rankings: list[StockRanking]) -> dict:
        """Generate a comprehensive ranking report summary.

        Parameters
            rankings: List of StockRanking objects (sorted by composite score)

        Returns
            Dictionary with report summary statistics
        """
        if not rankings:
            return {"error": "No rankings to report"}

        n = len(rankings)
        report = {
            "total_screened": n,
            "composite_score": {
                "mean": round(sum(r.composite_score for r in rankings) / n, 2),
                "median": round(sorted([r.composite_score for r in rankings])[n // 2], 2),
                "min": round(min(r.composite_score for r in rankings), 2),
                "max": round(max(r.composite_score for r in rankings), 2),
            },
            "factor_averages": {
                "quality": round(sum(r.quality_score for r in rankings) / n, 2),
                "growth": round(sum(r.growth_score for r in rankings) / n, 2),
                "value": round(sum(r.value_score for r in rankings) / n, 2),
                "momentum": round(sum(r.momentum_score for r in rankings) / n, 2),
            },
            "multibagger_distribution": {
                "3x_prob_mean": round(
                    sum(r.multibagger_3x_prob for r in rankings) / n, 3
                ),
                "5x_prob_mean": round(
                    sum(r.multibagger_5x_prob for r in rankings) / n, 3
                ),
                "10x_prob_mean": round(
                    sum(r.multibagger_10x_prob for r in rankings) / n, 3
                ),
                "strong_mb_count": sum(
                    1 for r in rankings if r.multibagger_10x_prob > 0.5
                ),
                "moderate_mb_count": sum(
                    1 for r in rankings if r.multibagger_5x_prob > 0.5
                ),
            },
            "qualified_count": sum(1 for r in rankings if r.is_qualified()),
            "top_10": [
                {
                    "symbol": r.symbol,
                    "composite_score": r.composite_score,
                    "multibadge_tier": r.multibadge_tier(),
                    "tview_url": r.tview_url,
                }
                for r in rankings[:10]
            ],
        }

        return report


# Alias for backward compatibility
__all__ = [
    "StockRanking",
    "RankingsEngine",
]
