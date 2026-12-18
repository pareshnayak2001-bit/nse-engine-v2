# NSE Engine V2

An independent research, screening, ranking, forecasting and paper-trading platform for NSE-listed equities.

> **Safety boundary:** This project is for research and paper trading. It does not place live orders, access broker trading endpoints, or make guaranteed-return claims. Forecasts are estimates and must be validated out of sample before being used in decisions.

## Design principles

- Keep V2 independent of the existing `nse-engine` repository.
- Separate raw data, point-in-time features, model outputs and portfolio simulations.
- Prevent look-ahead bias and survivorship bias in historical research.
- Track data provenance, timestamps, corporate actions and model versions.
- Compare every strategy with suitable benchmarks after costs and slippage.
- Prefer explainable scores and calibrated probabilities over unsupported "multibagger" labels.
- Never commit API keys, credentials, account identifiers or private datasets.

## Planned modules

| Module | Purpose |
| --- | --- |
| Universe and data | NSE instruments, historical prices, corporate actions and reference data |
| Fundamentals | Financial statements, ratios, growth, cash flow and quality checks |
| Screening | Liquidity, trend, momentum, quality, valuation and governance filters |
| Forecasting | 3, 6 and 12-month return distributions with uncertainty |
| Long-term potential | Evidence-based growth and rerating assessment |
| Risk | Drawdown, volatility, liquidity, concentration and downside scenarios |
| Backtesting | Point-in-time simulations, transaction costs and benchmark comparison |
| Paper portfolio | Signals, positions, rebalance history and performance attribution |
| Dashboard | Research views, rankings, watchlists and model monitoring |

## Project status

Initial scaffold. No stock recommendations or live predictions are produced yet. Each module will be implemented with tests and data-quality checks before integration.

## Quick start

Python 3.11 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install -e ".[dev]"
pytest
```

## Configuration and secrets

Copy `.env.example` to `.env` for local settings. Keep `.env` out of version control. Provider credentials should be supplied through environment variables or a secret manager, never hard-coded.

## Development sequence

1. Establish data contracts, market calendar and instrument master.
2. Build validated price and corporate-action ingestion.
3. Add point-in-time fundamental snapshots.
4. Implement screening and transparent scoring.
5. Establish a leakage-safe backtesting framework.
6. Add forecast models and probability calibration.
7. Build portfolio simulation and dashboard.
8. Evaluate robustness across market regimes before considering wider use.

## Disclaimer

This software is an analytical tool, not investment advice. Market data may be delayed, incomplete or incorrect. Past performance does not guarantee future results.
