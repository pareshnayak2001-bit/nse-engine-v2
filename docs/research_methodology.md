# Research Methodology Baseline

## Point-in-time fundamentals

A financial figure may be used in a historical simulation only after its public
publication timestamp. The financial period end is not the publication date.
For example, a year ending on 31 March cannot be treated as known to the market
on 31 March unless a valid publication occurred by then.

Restatements and revised filings must be retained as separate dated observations.
Do not overwrite the original reported value. Historical feature generation
must select only observations whose published_at is no later than the
simulation decision timestamp.

The retrieved_at field records when this system or its provider obtained the
record. It supports provenance and data-latency checks; it is not a substitute
for the source's original public timestamp.

## Forward return labels

The baseline supervised-learning label convention assumes a signal is generated
after the close of session t. The earliest executable entry is therefore the
open of the next trading session. A horizon of h sessions exits at the close
of session t + h.

Default research horizons are 63, 126 and 252 trading sessions as approximations
for 3, 6 and 12 months. Production evaluation must use the exchange trading
calendar and explicitly record the actual dates.

Execution cost haircuts can be supplied in basis points. This initial label
builder is not a complete backtester: it does not model market impact, taxes,
liquidity, corporate-action cash flows, position sizing or portfolio overlap.

Use consistently corporate-action-adjusted open and close prices. Do not mix
adjusted close with unadjusted open.

## Controls required before performance claims

- Use point-in-time universes, including delisted securities where data is available.
- Separate training, validation and untouched test periods chronologically.
- Use walk-forward evaluation and purge overlapping labels where appropriate.
- Include brokerage, taxes, exchange charges, slippage and realistic liquidity limits.
- Compare results with appropriate total-return benchmarks.
- Report drawdowns, turnover, hit rate, exposure and uncertainty, not just CAGR.
- Record data vendor, extraction time, model version and configuration for each run.
