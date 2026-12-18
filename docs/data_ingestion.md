# Free Data Ingestion Workflow

The first ingestion release is deliberately file-based. It has no paid API
dependency and makes no assumptions that an unofficial endpoint is stable.

## Local setup

```bash
python -m pip install -e ".[dev]"
```

## Import a daily OHLCV CSV

The importer accepts common column aliases for symbol, date, open, high, low,
close and volume.

```bash
python -m nse_engine.cli import-prices \
  --csv data/incoming/daily_prices.csv \
  --source "NSE bhavcopy download"
```

Rows that fail validation are excluded from the database and written to
`data/rejected_prices.csv`. Each run is recorded in the SQLite ingestion
ledger. Re-importing the same symbol and date updates the existing row rather
than creating a duplicate.

## Import an instrument master

```bash
python -m nse_engine.cli import-instruments \
  --csv data/incoming/instruments.csv \
  --source "NSE instrument master"
```

At minimum, the instrument file must contain a symbol and company name. Common
symbol and company-name header variants are supported.

## Database tables

- `instruments`: symbol identity, company name, exchange, series and ISIN.
- `daily_prices`: daily OHLCV and source provenance.
- `corporate_actions`: schema for split, bonus, dividend and other actions.
- `ingestion_runs`: import counts, timestamps, status and error summaries.

## Data integrity rules

- Reject non-positive prices, invalid OHLC ranges and negative volume.
- Keep the source name and retrieval timestamp with each price observation.
- Preserve rejected rows for inspection; do not silently discard them.
- Use a composite symbol/date key to prevent duplicate daily bars.
- Do not treat raw close as a total-return series.
- Corporate actions must be applied in a separate, tested adjustment layer.
- Do not combine adjusted close with unadjusted open in forward-return labels.

## Free data source policy

Use exchange-published downloads and company disclosures where permitted.
Unofficial endpoints may be rate-limited, changed or subject to terms of use.
Before adding an automated provider, document its access method, update
frequency, coverage, licensing/terms and fallback. No source is assumed to be
complete merely because it is free.
