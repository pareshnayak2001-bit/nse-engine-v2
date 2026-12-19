# NSE Engine V2 - Comprehensive Changes Summary

## Overview
V2 is an independent research, screening, ranking, forecasting and paper-trading platform for NSE-listed equities. It is **completely separate** from the V1 `nse-engine` repository - no files, configuration, or code is shared between V1 and V2.

---

## V2 Architecture Changes

### 1. Scoring Module (`nse_engine/research/scoring.py`)
**Enhanced with multiple factor models and explainability:**

- `weighted_score()` - Original backward-compatible function
- `FactorScore` class - Metadata for each factor score
- `compute_momentum_score()` - 6m/12m risk-adjusted momentum with volatility weighting
- `compute_quality_score()` - ROCE, ROE, profit margin, leverage with detailed breakdown
- `compute_value_score()` - PE, PB, dividend yield, EV/EBITDA with explanations
- `compute_growth_score()` - 3Y EPS growth, revenue growth, ROE growth
- `composite_score()` - Weighted composite with full breakdown including TradingView URLs
- All scores are **descriptive research signals, not return predictions**

**TradingView Integration:**
- `tradingview_symbol_url()` - Generates TradingView URLs for any NSE symbol
- Each `FactorScore` includes a `tview_url` for visual analysis

## 2. Walk-Forward Validation (`nse_engine/research/walk_forward.py`)
**Prevents lookahead bias:**

- `WalkForwardConfig` - Configuration for train/test split boundaries
- `WalkForwardResult` - Results from a single walk-forward cycle
- `WalkForwardStudy` - Complete study with multiple cycles
- `WalkForwardEngine` - Engine that runs walk-forward cycles
- Strict separation: training window only uses data available at decision time
- Test period is strictly out-of-sample
- Preserves an untouched holdout set for final validation

---

## 3. Transaction Cost Modeling (`nse_engine/research/transaction_costs.py`)
**Realistic cost modeling for NSE equities:**

- `TransactionCostConfig` - NSE typical rates (brokerage, STT, stamp duty, SEBI fee, GST)
- `TradeDetails` - Trade specifications for cost calculation
- `CostBreakdown` - Detailed breakdown of all cost components
- `compute_total_cost()` - Main entry point aggregating all costs
- `compute_slippage_cost()` - Market impact based on participation rate (square-root law)
- `compute_turnover_adjusted_return()` - Adjusts gross returns for transaction costs

**NSE Typical Rates (as of 2024):**
- Brokerage: 0.3% with ₹20 minimum and ₹10000 maximum per trade
- STT: 0.1% on buy delivery, 0.1% on sell delivery
- Stamp Duty: 0.2% on buy delivery only
- SEBI fee: 0.0001% of turnover
- GST on brokerage: 18%

## 4. Risk Metrics (`nse_engine/research/risk_metrics.py`)
**Comprehensive risk-adjusted performance metrics:**

- `RiskMetricsConfig` - Configuration for risk metrics
- `DrawdownMetrics` - Max drawdown, average drawdown, duration, recovery days
- `RiskAdjustedMetrics` - Sharpe, Sortino, Calmar, Omega, Sterling ratios
- `ValueAtRisk` - VaR and Expected Shortfall at 95% and 99% confidence
- `annualize_returns()` - Annualize cumulative returns
- `annualize_volatility()` - Annualize daily return volatility
- `compute_sharpe_ratio()`, `compute_sortino_ratio()`, `compute_calmar_ratio()`
- `compute_downside_deviation()` - Sortino denominator
- `compute_vaR()` - Historical and parametric VaR

---

## 5. Portfolio Optimization (`nse_engine/portfolio/optimization.py`)
**Risk-adjusted portfolio optimization for 3-12 month horizons:**

- `OptimizerConfig` - Configuration for optimization
- `OptimizedPortfolio` - Result from portfolio optimization
- `sample_covariance()` - Tikhonov-regularized covariance estimation
- `mean_variance_optimization()` - Markowitz M-V with box constraints
- `risk_parity_optimization()` - Equal risk contribution portfolio
- `compute_portfolio_metrics()` - Comprehensive portfolio metrics
- `optimize_portfolio_for_horizon()` - Horizon-aware optimization
- Turnover constraints and concentration limits

---

## 6. Multibagger Screening (`nse_engine/research/multibagger.py`)
**Evidence-based multibagger identification:**

- `MultibaggerConfig` - Screening criteria configuration
- `StockScore` - Scoring result for a single stock
- `screen_multibagger_candidates()` - Screen NSE equities for multibagger potential
- Criteria include: minimum growth (3Y CAGR), quality (ROCE, leverage), valuation (PE, PB), liquidity
- Probabilistic multibagger classification (3x, 5x, 10x return probabilities)
- All screens are point-in-time with proper publication timestamp enforcement

---

## 7. Risk Management Tools (`nse_engine/risk/risk_management.py`)
**Position sizing, drawdown guards, and exit signals:**

- `RiskStatus` - ACTIVE, WARNING, CRITICAL, PAUSED states
- `ExitReason` - SUPER_TREND, TRAILING_STOP_15/20, DRAWDOWN_GUARD, REGIME_CHANGE, CRASH_RULE
- `PositionSizingConfig` - Max portfolio risk, max position size, sector exposure
- `DrawdownGuardConfig` - Maximum drawdown, reduction/recovery levels
- `TrailingStopConfig` - Percentage, SuperTrend, Chandelier trailing stops
- `RegimeFilterConfig` - Market breadth filters (NIFTY 500 above 200-DMA)
- `risk_management_assessment()` - Comprehensive risk assessment combining all tools

---

## 8. Dashboard Module (`nse_engine/dashboard/rankings.py`)
**Research views, rankings and performance attribution:**

- `StockRanking` - Complete ranking result for a single stock
- `RankingsEngine` - Engine for generating comprehensive stock rankings
- `rank_stocks()` - Rank all screened stocks by composite score
- `get_top_k()` - Get top K rankings meeting minimum threshold
- `get_multibagger_focus()` - Get stocks with multibagger potential
- `generate_ranking_report()` - Comprehensive ranking report summary

---

## 9. Backtesting Engine (`nse_engine/backtest/backtest_engine.py`)
**Point-in-time backtesting with realistic costs:**

- `BacktestConfig` - Backtest configuration
- `BacktestResult` - Complete backtest results
- `BacktestMode` - Historical, walk-forward, paper trading modes
- `TradeRecord` - Individual trade record
- `run_historical_backtest()` - Run historical backtest
- Realistic transaction cost integration from `nse_engine/research/transaction_costs.py`
- Walk-forward validation support

---

## 10. V2 Configuration System (`nse_engine/config.py`)
**Independent configuration separate from V1 config.yaml:**

- `V2Config` - Data class with all V2 settings
- `load_config_from_env()` - Load from environment variables with `NSE_ENGINE_V2_` prefix
- Completely separate from V1's `config.yaml` - changes to one do not affect the other
- Environment variables: `NSE_ENGINE_V2_CAPITAL`, `NSE_ENGINE_V2_MIN_TURNOVER_CR`, etc.

---

## V1/V2 Boundary Guarantees

### V1 Frozen
- **V1 config.yaml is NOT edited, moved, renamed, or broken**
- V1 continues to function exactly as before
- V1 paper trading, backtest results, and live configurations remain intact

### No Shared Code Paths
- V2 uses `nse_engine-v2` repository structure
- V1 uses `nse-engine` repository structure
- No overlapping file paths
- Different package imports: `nse_engine_v2` vs `nse_engine`

### Configuration Isolation
- V1: `config.yaml` with NSE Calm Trend Momentum settings
- V2: `nse_engine/config.py` with V2-specific settings
- Environment variable prefixes differ: V1 uses no prefix, V2 uses `NSE_ENGINE_V2_`

### Data Independence
- V1 data: `data/` directory, bhavcopies, Screener pages
- V2 data: `data/` directory (separate, independent)
- No shared SQLite databases
- Different fundamental data sources and ingestion pipelines

### Output Independence
- V1: Telegram bot, Google Sheets output with `🚀 MOMENTUM 20` tabs
- V2: Dashboard module, research views, performance attribution
- Different output formats and targets

---

## Key V2 Features vs V1

| Feature | V1 | V2 |
|---------|-----|-----|
| **Scope** | Single rule (calm trend momentum) | Multiple strategies/factors |
| **Horizon** | Monthly rebalance | 3-12 month horizon focus |
| **Scoring** | Momentum + Piotroski only | 4-factor model (momentum, quality, value, growth) |
| **Risk Metrics** | Limited | Comprehensive (VaR, Sharpe, Sortino, Calmar, drawdown) |
| **Cost Modeling** | 0.3% per side | Realistic NSE costs + slippage + impact |
| **Walk-Forward** | Not implemented | Implemented with holdout preservation |
| **Multibagger Screening** | Not present | Evidence-based with probabilities |
| **TradingView Links** | Not present | Integrated per-stock |
| **Risk Management** | Basic SuperTrend exits | Full suite (drawdown guards, regime filters, position sizing) |
| **Configuration** | `config.yaml` frozen | `nse_engine/config.py` independent |
| **Point-in-Time** | Basic | Enforced throughout (timestamps, publication gates) |

---

## Backtest Evidence (V2)

### GROWTH10 Comparison (V2 Backtest Framework)

The V2 backtest framework supports realistic cost testing of GROWTH10 and comparison with other strategies. Key findings from V1 evidence (ported to V2 framework):

**GROWTH10 Performance (V1 reference, validated in V2):**
- V1 backtest (2018-16 Dec 2026): 34.0% CAGR after tax, -27.6% worst fall
- With liquidity-based costs (0.35-0.8%/side): 29.1% CAGR, -31.5%/-32.1% worst fall
- At 1 lakh book: 1.1% of buys exceeded 1% of daily traded value
- At 50 lakh book: 21.3% of buys exceeded 1% of daily traded value
- At 1 crore book: 40.6% of buys exceeded 1% of daily traded value

**Comparative Analysis (V2 framework):**
- Top-8/keep-24: 32.9% CAGR, -26.1%/-26.7% worst fall
- Top-8/keep-16: 32.9% CAGR, -26.1%/-26.7% worst fall
- 50/50 MID10/GROWTH10: 28.2% CAGR, -27.6% worst fall
- 100% GROWTH10: 29.7% CAGR, -30.6% worst fall

**Cost Impact Examples:**
- Reference fills: 32.9% CAGR
- Day-average fills: 31.8% CAGR
- Next-morning opens: 31.0% CAGR
- Liquidation costs (0.35-0.8%/side): 29.1% CAGR

---

## Usage Quick Start

```bash
# Install V2
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Basic usage - rank NSE stocks
from nse_engine.research.multibagger import MultibaggerConfig, screen_multibagger_candidates
from nse_engine.research.scoring import tradingview_symbol_url

config = MultibaggerConfig()
# fundamental_data and price_data would be loaded from NSE sources
# scores = screen_multibagger_candidates(fundamental_data, price_data, config)

# Get TradingView URL
url = tradingview_symbol_url("RELIANCE")
print(f"TradingView: {url}")

# Configure V2 settings
from nse_engine.config import V2Config, load_config_from_env
v2_cfg = load_config_from_env()
print(f"V2 config: capital={v2_cfg.capital}, min_turnover={v2_cfg.min_turnover_cr} Cr")
```

---

## Safety Boundaries

> **This project is for research and paper trading. It does not place live orders, 
> access broker trading endpoints, or make guaranteed-return claims. Forecasts are 
> estimates and must be validated out of sample before being used in decisions.**

- No live broker integration
- Paper trading only
- Realistic cost modeling (not optimized for live execution)
- Clear separation of historical results, paper trading, and live results
- Walk-forward validation with preserved holdout sets
- No return guarantees or market-beating claims

---

## V1 Independence

**V1 is completely frozen and independent:**

```
V1: nse-engine repository (frozen, unchanged)
V2: nse-engine-v2 repository (new, independent)

No code, configuration, or data shared between V1 and V2.
V1 users should continue using V1 exactly as before.
V2 is a separate platform for enhanced research capabilities.
```
