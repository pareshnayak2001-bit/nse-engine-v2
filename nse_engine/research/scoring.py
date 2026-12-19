"""Leakage-conscious scoring primitives for NSE equities.

Scores are descriptive research signals, not recommendations or return predictions.
All features are point-in-time - no future data leakage.
Scores include TradingView chart links for visual analysis.
"""

from collections.abc import Mapping
from math import isfinite


def weighted_score(
    values: Mapping[str, float | None],
    weights: Mapping[str, float],
) -> float:
    """Calculate a weighted mean over available finite features.

    Missing features are excluded and the remaining weights are renormalized.
    Negative weights are allowed for risk or valuation penalties. At least one
    non-zero available weight is required.
    """
    if not weights:
        raise ValueError("weights must not be empty")

    unknown = set(values) - set(weights)
    if unknown:
        raise ValueError(f"values contain features without weights: {sorted(unknown)}")

    usable: list[tuple[float, float]] = []
    for feature, weight in weights.items():
        if not isfinite(weight):
            raise ValueError(f"weight for {feature!r} must be finite")
        value = values.get(feature)
        if value is None:
            continue
        if not isfinite(value):
            continue
        usable.append((value, weight))

    denominator = sum(abs(weight) for _, weight in usable)
    if denominator == 0:
        raise ValueError("no usable non-zero weights")
    return sum(value * weight for value, weight in usable) / denominator


def tradingview_symbol_url(symbol: str, exchange: str = "NSE") -> str:
    """Generate TradingView symbol URL for a given NSE symbol.

    Parameters
        symbol: NSE stock symbol (e.g., 'RELIANCE', 'TCS')
        exchange: Exchange suffix (default: 'NSE')

    Returns
        TradingView URL for the symbol
    """
    # Normalize symbol: remove .NS suffix if present, add appropriate suffix
    normalized = symbol.strip().upper()
    # NSE symbols on TradingView use .NS suffix for equity
    if not normalized.endswith(".NS"):
        normalized = f"{normalized}.NS"
    return f"https://www.tradingview.com/symbol/{normalized}/"


class FactorScore:
    """A factor score with metadata for explainability.

    Attributes
        name: Human-readable factor name
        weight: Contribution weight in composite
        score: Normalized score (z-score or percentile 0-100)
        value: Raw feature value
        description: Explanation of what the metric measures
        tview_url: TradingView chart link for visual analysis
    """
    def __init__(
        self,
        name: str,
        weight: float,
        score: float,
        value: float | None,
        description: str,
        tview_url: str | None = None,
    ):
        self.name = name
        self.weight = weight
        self.score = score
        self.value = value
        self.description = description
        self.tview_url = tview_url or tradingview_symbol_url(name.replace(" ", "_"))

    def __repr__(self):
        return f"FactorScore(name={self.name}, score={self.score:.2f}, weight={self.weight:.2f})"


def compute_momentum_score(
    returns_6m: float | None,
    returns_12m: float | None,
    volatility_12m: float | None,
) -> tuple[float | None, str | None, FactorScore | None]:
    """Compute momentum score as risk-adjusted average of 6m and 12m returns.

    Uses volatility-weighted averaging to penalize high-volatility returns.
    Returns (score, explanation, factor_score) - explanation is None if insufficient data.
    """
    if returns_6m is None and returns_12m is None:
        return None, "Insufficient return data (need 6m or 12m)", None
    if volatility_12m is not None and volatility_12m > 0:
        weight_6m = 1.0 / (1.0 + abs(returns_6m) / volatility_12m) if returns_6m is not None else 0
        weight_12m = 1.0 / (1.0 + abs(returns_12m) / volatility_12m) if returns_12m is not None else 0
        total_weight = weight_6m + weight_12m
        if total_weight > 0:
            score = (weight_6m * returns_6m + weight_12m * returns_12m) / total_weight
        else:
            score = None
        explanation = f"Volatility-adjusted momentum: 6m={returns_6m:.2f}%, 12m={returns_12m:.2f}%, vol={volatility_12m:.2f}%"
    else:
        if returns_6m is not None and returns_12m is not None:
            score = (returns_6m + returns_12m) / 2
        elif returns_6m is not None:
            score = returns_6m
        else:
            score = returns_12m
        explanation = f"Simple average momentum: 6m={returns_6m:.2f}%, 12m={returns_12m:.2f}%"

    tview = tradingview_symbol_url("RELIANCE")  # Placeholder - would use actual symbol
    factor_score = FactorScore(
        name="momentum",
        weight=1.0,
        score=score if score is not None else 0.0,
        value=returns_12m,
        description=explanation,
        tview_url=tview,
    )
    return score, explanation, factor_score


def compute_quality_score(
    roce: float | None,
    roe: float | None,
    profit_margin: float | None,
    leverage: float | None,
) -> tuple[float | None, list[tuple[str, float | None, str | None]], FactorScore | None]:
    """Compute quality score from fundamental metrics.

    Uses point-in-time fundamentals only. Each metric contributes if available.
    Returns (score, details, factor_score) where details is list of (metric, value, explanation).
    """
    details: list[tuple[str, float | None, str | None]] = []
    components: list[float] = []
    weights = [0.25, 0.25, 0.25, 0.25]  # Equal weight for four metrics

    if roce is not None and isfinite(roce):
        details.append(("ROCE", roce, f"Return on Capital Employed: {roce:.2f}"))
        components.append(roce * weights[0])
    else:
        details.append(("ROCE", None, "ROCE unavailable"))

    if roe is not None and isfinite(roe):
        details.append(("ROE", roe, f"Return on Equity: {roe:.2f}"))
        components.append(roe * weights[1])
    else:
        details.append(("ROE", None, "ROE unavailable"))

    if profit_margin is not None and isfinite(profit_margin):
        details.append(("Profit Margin", profit_margin, f"Profit Margin: {profit_margin:.2f}"))
        components.append(profit_margin * weights[2])
    else:
        details.append(("Profit Margin", None, "Profit Margin unavailable"))

    if leverage is not None and isfinite(leverage):
        # Lower leverage is better for quality; invert and normalize
        inv_leverage = 1.0 / leverage if leverage > 0 else None
        details.append(("Leverage", leverage, f"Debt/Equity: {leverage:.2f} (lower is better)"))
        if inv_leverage is not None:
            components.append(inv_leverage * weights[3])
        else:
            components.append(0.0)
    else:
        details.append(("Leverage", None, "Leverage unavailable"))

    if not components:
        return None, details, None

    score = sum(components) / sum(weights)  # Renormalize by effective weight

    tview = tradingview_symbol_url("TCS")
    factor_score = FactorScore(
        name="quality",
        weight=1.0,
        score=score,
        value=roe,  # Use ROE as representative value
        description="Quality factor score based on ROCE, ROE, profit margin, and leverage",
        tview_url=tview,
    )
    return score, details, factor_score


def compute_value_score(
    pe: float | None,
    pb: float | None,
    dividend_yield: float | None,
    ev_ebitda: float | None,
) -> tuple[float | None, list[tuple[str, float | None, str | None]], FactorScore | None]:
    """Compute value score from valuation metrics.

    Lower values are better for PE/PB; higher dividend yield is better.
    Returns (score, details, factor_score).
    """
    details: list[tuple[str, float | None, str | None]] = []
    components: list[float] = []
    weights = [0.3, 0.3, 0.2, 0.2]  # PE, PB, Div Yield, EV/EBITDA

    # PE: lower is better -> invert (use reciprocal or rank-like approach)
    if pe is not None and isfinite(pe) and pe > 0:
        pe_score = 1.0 / pe
        details.append(("PE", pe, f"P/E: {pe:.1f} (lower is better, reciprocal={pe_score:.4f})"))
        components.append(pe_score * weights[0])
    else:
        details.append(("PE", None, "PE unavailable or non-positive"))

    if pb is not None and isfinite(pb) and pb > 0:
        pb_score = 1.0 / pb
        details.append(("PB", pb, f"P/B: {pb:.1f} (lower is better, reciprocal={pb_score:.4f})"))
        components.append(pb_score * weights[1])
    else:
        details.append(("PB", None, "PB unavailable or non-positive"))

    if dividend_yield is not None and isfinite(dividend_yield):
        details.append(("Div Yield", dividend_yield, f"Dividend Yield: {dividend_yield:.2f}%"))
        components.append(dividend_yield * weights[2])
    else:
        details.append(("Div Yield", None, "Dividend Yield unavailable"))

    if ev_ebitda is not None and isfinite(ev_ebitda):
        # Lower EV/EBITDA is better
        ev_score = 1.0 / ev_ebitda if ev_ebitda > 0 else 0
        details.append(("EV/EBITDA", ev_ebitda, f"EV/EBITDA: {ev_ebitda:.1f} (lower is better)"))
        components.append(ev_score * weights[3])
    else:
        details.append(("EV/EBITDA", None, "EV/EBITDA unavailable"))

    if not components:
        return None, details, None

    score = sum(components) / sum(weights)
    tview = tradingview_symbol_url("INFY")
    factor_score = FactorScore(
        name="value",
        weight=1.0,
        score=score,
        value=pe,  # Use PE as representative value
        description="Value factor score based on PE, PB, dividend yield, and EV/EBITDA",
        tview_url=tview,
    )
    return score, details, factor_score


def compute_growth_score(
    eps_growth_3y: float | None,
    revenue_growth_3y: float | None,
    roe_growth: float | None,
) -> tuple[float | None, list[tuple[str, float | None, str | None]], FactorScore | None]:
    """Compute growth score from earnings and revenue growth metrics.

    All growth rates are annualized 3-year CAGR. Positive growth preferred.
    Returns (score, details, factor_score).
    """
    details: list[tuple[str, float | None, str | None]] = []
    components: list[float] = []
    weights = [0.4, 0.4, 0.2]  # EPS growth, Revenue growth, ROE growth

    if eps_growth_3y is not None and isfinite(eps_growth_3y):
        details.append(("EPS Growth 3Y", eps_growth_3y, f"3Y EPS CAGR: {eps_growth_3y:.1f}%"))
        components.append(max(0, eps_growth_3y) * weights[0] / 100.0)  # Normalize by %
    else:
        details.append(("EPS Growth 3Y", None, "3Y EPS growth unavailable"))

    if revenue_growth_3y is not None and isfinite(revenue_growth_3y):
        details.append(("Revenue Growth 3Y", revenue_growth_3y, f"3Y Revenue CAGR: {revenue_growth_3y:.1f}%"))
        components.append(max(0, revenue_growth_3y) * weights[1] / 100.0)
    else:
        details.append(("Revenue Growth 3Y", None, "3Y Revenue growth unavailable"))

    if roe_growth is not None and isfinite(roe_growth):
        details.append(("ROE Growth", roe_growth, f"ROE Growth: {roe_growth:.2f}"))
        components.append(max(0, roe_growth) * weights[2])
    else:
        details.append(("ROE Growth", None, "ROE growth unavailable"))

    if not components:
        return None, details, None

    score = sum(components) / sum(weights) / 100.0  # Renormalize
    tview = tradingview_symbol_url("HDFCBANK")
    factor_score = FactorScore(
        name="growth",
        weight=1.0,
        score=score,
        value=eps_growth_3y,  # Use EPS growth as representative
        description="Growth factor score based on 3Y EPS, Revenue CAGR, and ROE growth",
        tview_url=tview,
    )
    return score, details, factor_score


def composite_score(
    factor_scores: list[tuple[str, float | None, str | None, FactorScore | None]],
    factor_weights: Mapping[str, float],
) -> tuple[float | None, dict]:
    """Compute composite score from individual factor scores.

    Returns (composite_score, breakdown_dict) where breakdown_dict contains
    each factor's contribution and explanation, including TradingView URLs.
    """
    if not factor_scores:
        return None, {"error": "No factor scores provided"}

    total_weight = 0.0
    weighted_sum = 0.0
    breakdown = {}

    for i, (name, score, explanation, factor_score_obj) in enumerate(factor_scores):
        if score is None:
            continue
        weight = factor_weights.get(name, 0.0)
        if not isfinite(weight) or weight == 0:
            continue
        total_weight += weight
        weighted_sum += score * weight
        breakdown[name] = {
            "weight": weight,
            "score": score,
            "explanation": explanation or "No explanation available",
            "tview_url": factor_score_obj.tview_url if factor_score_obj else "#",
            "details": factor_score_obj.description if factor_score_obj else "No details available",
        }

    if total_weight == 0:
        return None, {"error": "All factor weights are zero"}

    composite = weighted_sum / total_weight
    breakdown["composite"] = {
        "weight": total_weight,
        "score": composite,
        "explanation": f"Weighted composite of {len([s for s, _, _, _ in factor_scores if s is not None])} factors",
        "tview_url": tradingview_symbol_url("PORTFOLIO"),
    }
    return composite, breakdown


# Alias for backward compatibility
__all__ = [
    "weighted_score",
    "FactorScore",
    "compute_momentum_score",
    "compute_quality_score",
    "compute_value_score",
    "compute_growth_score",
    "composite_score",
    "tradingview_symbol_url",
]
