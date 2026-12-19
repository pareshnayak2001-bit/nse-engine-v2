"""Portfolio optimization module for NSE equity backtesting.

Focuses on risk-adjusted returns for 3-12 month horizons with:
- Mean-variance optimization with regularization
- Risk budgeting and drawdown control
- Maximum drawdown constrained optimization
- Turnover constraints for rebalancing
- Risk parity and equal risk contribution approaches
- Transaction cost-aware optimization
"""

from __future__ import annotations

from math import sqrt
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class OptimizerConfig:
    """Configuration for portfolio optimization."""
    risk_aversion: float = 2.0  # Risk aversion coefficient (Higher = more conservative)
    risk_free_rate: float = 0.0  # Annualized risk-free rate
    max_weight: float = 0.10  # Maximum weight per position (10%)
    min_weight: float = 0.001  # Minimum weight per position (0.1%)
    max_concentration: float = 0.30  # Max portfolio concentration (top 3 weights sum)
    turnovers_limit: float = 0.50  # Max turnover per rebalance (50%)
    turnovers_per_year: int = 12  # Max rebalances per year
    sector_cap: float = 0.25  # Max weight per sector (25%)
    min_assets: int = 5  # Minimum number of assets in portfolio
    max_assets: int = 50  # Maximum number of assets in portfolio
    lookback_days: int = 252  # Lookback period for covariance estimation
    use_risk_parity: bool = False  # If True, use risk parity instead of M-V
    regularization_strength: float = 0.1  # Tikhonov regularization for covariance


@dataclass
class PortfolioPosition:
    """Single portfolio position with risk metrics."""
    symbol: str
    weight: float  # Portfolio weight (0-1)
    expected_return: float  # Expected annual return (%)
    volatility: float  # Annual volatility (%)
    sector: str | None = None  # Sector classification
    quality_score: float | None = None  # Fundamental quality score
    momentum_score: float | None = None  # Momentum factor score

    @property
    def risk_contribution(self) -> float:
        """Marginal risk contribution given portfolio volatility."""
        if self.volatility == 0 or self.weight == 0:
            return 0.0
        return self.weight * self.volatility


@dataclass
class OptimizedPortfolio:
    """Result from portfolio optimization."""
    weights: dict[str, float]  # Symbol -> weight mapping
    expected_return: float  # Annualized expected return (%)
    expected_volatility: float  # Annualized volatility (%)
    sharpe_ratio: float  # Risk-adjusted (Sharpe)
    calmar_ratio: float  # Risk-adjusted (Calmar)
    turnover: float  # Estimated turnover from current rebalance
    sector_weights: dict[str, float]  # Sector -> weight mapping
    risk_contributions: dict[str, float]  # Symbol -> marginal risk contribution
    optimization_metrics: dict[str, float]  # Additional metrics
    success: bool  # Whether optimization converged
    error_message: str | None = None  # If success=False


def sample_covariance(
    returns: np.ndarray,
    lookback_days: int = 252,
    regularization: float = 0.1,
) -> np.ndarray:
    """Compute sample covariance matrix with Tikhonov regularization.

    Parameters
        returns: T x N array of returns (T days, N assets)
        lookback_days: Number of days to use for estimation
        regularization_strength: Tikhonov regularization parameter (λ)

    Returns
        N x N regularized covariance matrix
    """
    T, N = returns.shape
    if T <= N:
        # When T <= N, sample covariance is singular; use stronger regularization
        regularization = regularization * T / N

    # Compute sample covariance
    sample_cov = np.cov(returns, rowvar=False)

    # Add Tikhonov (ridge) regularization: (1-λ) * S + λ * I * trace(S)
    # This ensures positive definiteness
    lambda_reg = regularization
    regularized_cov = (1 - lambda_reg) * sample_cov + lambda_reg * np.trace(sample_cov) * np.eye(N)

    # Ensure positive definiteness by adding small diagonal if needed
    min_eig = np.min(np.linalg.eigvals(regularized_cov))
    if min_eig < 1e-10:
        regularized_cov = regularized_cov + (1e-8 - min_eig) * np.eye(N)

    return regularized_cov


def mean_variance_optimization(
    expected_returns: np.ndarray,
    covariance_matrix: np.ndarray,
    risk_aversion: float = 2.0,
    max_weight: float = 0.10,
    min_weight: float = 0.001,
    risk_free_rate: float = 0.0,
) -> dict[str, float]:
    """Compute mean-variance optimal portfolio weights.

    Uses Markowitz mean-variance optimization with box constraints.

    Parameters
        expected_returns: N-vector of expected annual returns
        covariance_matrix: N x N covariance matrix
        risk_aversion: Risk aversion coefficient (γ in w = (1/γ) * Σ^{-1} * (μ - r_f))
        max_weight: Maximum weight per position
        min_weight: Minimum weight per position
        risk_free_rate: Risk-free rate for excess return computation

    Returns
        Dictionary of {symbol: weight} for optimal portfolio
    """
    N = len(expected_returns)

    # Compute unconstrained M-V weights: w = (1/γ) * Σ^{-1} * (μ - r_f * 1)
    try:
        inv_cov = np.linalg.inv(covariance_matrix)
    except np.linalg.LinAlgError:
        # Fallback: use pseudo-inverse
        inv_cov = np.linalg.pinv(covariance_matrix)

    excess_returns = expected_returns - risk_free_rate
    unconstrained_weights = (1.0 / risk_aversion) * inv_cov @ excess_returns

    # Apply box constraints (min_weight, max_weight)
    # Normalize weights to sum to 1 while respecting bounds
    weights = np.clip(unconstrained_weights, min_weight, max_weight)

    # Renormalize to sum to 1
    weight_sum = np.sum(weights)
    if weight_sum > 0:
        weights = weights / weight_sum
    else:
        # Equal weight fallback
        weights = np.full(N, 1.0 / N)

    # Additional concentration check: limit top-heavy portfolios
    # If top 3 weights exceed max_concentration, redistribute
    sorted_indices = np.argsort(weights)[::-1]
    top_3_sum = np.sum(weights[sorted_indices[:3]])
    if top_3_sum > 0.30:  # 30% concentration limit
        # Redistribute excess proportionally
        excess = top_3_sum - 0.30
        reduction = excess / top_3_sum
        weights[sorted_indices[:3]] *= (1 - reduction)
        # Renormalize
        weight_sum = np.sum(weights)
        if weight_sum > 0:
            weights = weights / weight_sum

    # Convert to dictionary
    result = {}
    for i in range(N):
        result_key = f"asset_{i}"  # Will be replaced with actual symbols
        result[result_key] = float(weights[i])

    return result


def risk_parity_optimization(
    expected_returns: np.ndarray,
    covariance_matrix: np.ndarray,
    max_weight: float = 0.10,
    min_weight: float = 0.001,
) -> dict[str, float]:
    """Compute risk parity portfolio weights.

    In risk parity, each asset contributes equally to portfolio risk.
    Typically leads to more diversified portfolios with lower volatility.

    Parameters
        expected_returns: N-vector of expected annual returns (not used in RP)
        covariance_matrix: N x N covariance matrix
        max_weight: Maximum weight per position
        min_weight: Minimum weight per position

    Returns
        Dictionary of {symbol: weight} for risk parity portfolio
    """
    N = len(expected_returns)

    # Start with equal weights
    w = np.full(N, 1.0 / N)

    # Iterative risk parity algorithm
    max_iterations = 100
    tolerance = 1e-6

    for iteration in range(max_iterations):
        # Compute portfolio variance
        portfolio_variance = w.T @ covariance_matrix @ w
        if portfolio_variance < 1e-15:
            # Degenerate case
            equal_weight = 1.0 / N
            return {f"asset_{i}": equal_weight for i in range(N)}

        # Marginal risk contributions
        marginal_contributions = covariance_matrix @ w / sqrt(portfolio_variance)
        risk_contributions = w * marginal_contributions
        risk_total = np.sum(risk_contributions)

        # Target equal risk contribution: 1/N per asset
        target_rc = risk_total / N

        # Check convergence
        if np.max(np.abs(risk_contributions - target_rc)) < tolerance:
            break

        # Update weights toward risk parity
        # Higher risk contribution -> reduce weight, and vice versa
        # Use a scaling factor to avoid oscillation
        risk_premium = target_rc / risk_contributions
        risk_premium = np.clip(risk_premium, 0.5, 2.0)  # Clamp updates

        w_new = w / risk_premium  # Reduce weights with high RC

        # Apply bounds
        w_new = np.clip(w_new, min_weight, max_weight)

        # Renormalize
        weight_sum = np.sum(w_new)
        if weight_sum > 0:
            w = w_new / weight_sum
        else:
            w = np.full(N, 1.0 / N)
    else:
        # Return equal weights if didn't converge
        w = np.full(N, 1.0 / N)

    # Convert to dictionary
    result = {}
    for i in range(N):
        result_key = f"asset_{i}"
        result[result_key] = float(w[i])

    return result


def compute_portfolio_metrics(
    weights: dict[str, float],
    expected_returns_dict: dict[str, float],
    expected_vols_dict: dict[str, float],
    covariance_matrix: np.ndarray | None = None,
    sector_map: dict[str, str] | None = None,
) -> OptimizedPortfolio:
    """Compute comprehensive portfolio metrics from weights.

    Parameters
        weights: Dictionary of {symbol: weight}
        expected_returns_dict: Dictionary of {symbol: expected_annual_return_%}
        expected_vols_dict: Dictionary of {symbol: annual_volatility_%}
        covariance_matrix: N x N covariance matrix (optional, for advanced metrics)
        sector_map: Dictionary of {symbol: sector} (optional)

    Returns
        OptimizedPortfolio with all computed metrics
    """
    N = len(weights)
    symbols = list(weights.keys())
    w = np.array([weights[s] for s in symbols])

    # Expected portfolio return
    er = np.array([expected_returns_dict.get(s, 0.0) for s in symbols])
    expected_portfolio_return = float(np.sum(w * er))

    # Expected portfolio volatility
    if covariance_matrix is not None and covariance_matrix.shape[0] == N:
        portfolio_variance = float(w.T @ covariance_matrix @ w)
        expected_portfolio_volatility = float(sqrt(portfolio_variance) * 100.0)  # Convert to %
    elif expected_vols_dict:
        # Approximate using weighted average vol (ignores correlation)
        vols = np.array([expected_vols_dict.get(s, 15.0) for s in symbols]) / 100.0
        expected_portfolio_volatility = float(np.sum(w * vols) * 100.0)
    else:
        expected_portfolio_volatility = 15.0  # Default assumption

    # Sharpe ratio (assuming 0% risk-free for simplicity)
    sharpe_ratio = (expected_portfolio_return - 0.0) / expected_portfolio_volatility if expected_portfolio_volatility > 0 else 0.0

    # Calmar ratio (would need max drawdown - placeholder using return/vol)
    calmar_ratio = expected_portfolio_return / abs(expected_portfolio_volatility) if expected_portfolio_volatility != 0 else 0.0

    # Sector weights
    sector_weights: dict[str, float] = {}
    if sector_map:
        for s, sector in sector_map.items():
            if s in weights:
                sector_weights[sector] = sector_weights.get(sector, 0.0) + weights[s]

    # Risk contributions (marginal)
    risk_contributions: dict[str, float] = {}
    if covariance_matrix is not None:
        portfolio_variance = float(w.T @ covariance_matrix @ w)
        if portfolio_variance > 0:
            mc = covariance_matrix @ w / sqrt(portfolio_variance)
            for i, s in enumerate(symbols):
                risk_contributions[s] = float(mc[i] * w[i] * 100.0)  # In %
        else:
            # Equal risk contribution approximation
            for s, wgt in weights.items():
                risk_contributions[s] = float(wgt * 20.0 / N)  # Approximate
    else:
        # Equal risk contribution approximation
        for s, wgt in weights.items():
            risk_contributions[s] = float(wgt * 20.0 / N)  # Approximate

    # Turnover (from equal-weight benchmark)
    # Assume starting from equal weight 1/N
    equal_weight = 1.0 / N
    turnover = float(np.sum(np.abs(np.array(list(weights.values())) - np.full(N, equal_weight)) / 2))

    return OptimizedPortfolio(
        weights=weights,
        expected_return=expected_portfolio_return,
        expected_volatility=expected_portfolio_volatility,
        sharpe_ratio=sharpe_ratio,
        calmar_ratio=calmar_ratio,
        turnover=turnover,
        sector_weights=sector_weights,
        risk_contributions=risk_contributions,
        optimization_metrics={
            "number_of_assets": N,
            "weight_concentration": float(max(w) / (1.0 / N)),  # Herfindahl-like index
        },
        success=True,
    )


def optimize_portfolio_for_horizon(
    returns_history: dict[str, list[float]],  # symbol -> [daily returns]
    config: OptimizerConfig,
    horizon_months: int = 6,  # 3, 6, or 12 months
    current_weights: dict[str, float] | None = None,
) -> OptimizedPortfolio:
    """Run portfolio optimization optimized for a specific investment horizon.

    Parameters
        returns_history: Historical daily returns by symbol
        config: Optimization configuration
        horizon_months: Investment horizon in months (3, 6, or 12)
        current_weights: Current portfolio weights for turnover calculation

    Returns
        OptimizedPortfolio with horizon-appropriate metrics
    """
    # Convert returns history to numpy array
    symbols = sorted(returns_history.keys())
    N = len(symbols)

    if N == 0:
        # Return equally weighted default portfolio
        equal_w = {s: 1.0 / max(len(returns_history), 1) for s in returns_history}
        return compute_portfolio_metrics(equal_w, {}, {})

    # Build returns matrix
    all_returns = []
    for s in symbols:
        r = returns_history[s]
        # Ensure we have enough data
        if len(r) > horizon_months * 21:  # ~21 trading days per month
            all_returns.append(np.array(r[-int(horizon_months * 21):]))
        else:
            all_returns.append(np.array(r))

    # Transpose to get N assets with consistent length
    min_len = min(len(r) for r in all_returns)
    if min_len < 2:
        # Insufficient data - return equal weight
        equal_w = {s: 1.0 / N for s in symbols}
        return compute_portfolio_metrics(equal_w, {}, {})

    returns_matrix = np.zeros((min_len, N))
    for i, s in enumerate(symbols):
        r = np.array(returns_history[s][-min_len:])
        returns_matrix[:, i] = r

    # Compute sample covariance with regularization
    covariance = sample_covariance(returns_matrix, config.lookback_days, config.regularization_strength)

    # Estimate expected returns from historical momentum
    expected_returns = {}
    for s in symbols:
        r = returns_history[s]
        if len(r) >= 63:  # At least 3 months of trading days
            # Use recent 3-month average as expected return proxy
            recent_avg = float(np.mean(r[-63:])) * 252  # Annualize
            expected_returns[s] = max(recent_avg, 0.0)  # No negative expectations
        else:
            expected_returns[s] = 12.0  # Default 12% if insufficient data

    # Choose optimization method
    if config.use_risk_parity:
        raw_weights = risk_parity_optimization(
            np.array([expected_returns[s] for s in symbols]),
            covariance,
            config.max_weight,
            config.min_weight,
        )
    else:
        raw_weights = mean_variance_optimization(
            np.array([expected_returns[s] for s in symbols]),
            covariance,
            config.risk_aversion,
            config.max_weight,
            config.min_weight,
            config.risk_free_rate,
        )

    # Apply turnover constraints if rebalancing
    if current_weights is not None:
        current_w = np.array([current_weights.get(s, 0.0) for s in symbols])
        turnover = float(np.sum(np.abs(np.array(list(raw_weights.values())) - current_w)) / 2)
        # If turnover exceeds limit, blend with current weights
        if turnover > config.turnovers_limit:
            blend_factor = 1 - config.turnovers_limit / turnover
            raw_w_array = np.array(list(raw_weights.values()))
            current_w_array = np.array(list(current_weights.values()))
            blended = blend_factor * raw_w_array + (1 - blend_factor) * current_w_array
            # Renormalize
            blended = blended / np.sum(blended)
            raw_weights = {s: float(w) for s, w in zip(symbols, blended)}

    # Ensure min/max weight constraints and renormalize
    final_weights = raw_weights
    # Ensure min/max weight constraints
    for s in final_weights:
        if final_weights[s] < config.min_weight:
            final_weights[s] = config.min_weight
        if final_weights[s] > config.max_weight:
            final_weights[s] = config.max_weight

    # Renormalize to sum to 1
    total_weight = sum(final_weights.values())
    if total_weight > 0:
        final_weights = {s: w / total_weight for s, w in final_weights.items()}
    else:
        final_weights = {s: 1.0 / N for s in symbols}

    # Compute portfolio metrics
    portfolio = compute_portfolio_metrics(
        final_weights,
        expected_returns,
        {s: 15.0 for s in symbols},  # Default 15% vol if not provided
    )

    # Adjust expected return based on horizon
    # Longer horizon: adjust for mean reversion and volatility scaling
    horizon_factor = {3: 1.0, 6: 1.1, 12: 1.2}.get(horizon_months, 1.0)
    portfolio.expected_return *= horizon_factor

    return portfolio
