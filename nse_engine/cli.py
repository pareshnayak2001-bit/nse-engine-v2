"""Command-line entry points for local research data."""

import argparse

from nse_engine.ingestion.csv_corporate_actions import import_corporate_actions_csv
from nse_engine.ingestion.csv_instruments import import_instrument_csv
from nse_engine.ingestion.csv_prices import import_price_csv
from nse_engine.storage.sqlite_store import SQLiteStore


def main() -> None:
    parser = argparse.ArgumentParser(prog="nse-engine")
    subparsers = parser.add_subparsers(dest="command", required=True)

    prices = subparsers.add_parser("import-prices", help="Import daily OHLCV from CSV")
    prices.add_argument("--csv", required=True)
    prices.add_argument("--db", default="data/nse_engine.sqlite")
    prices.add_argument("--source", required=True)
    prices.add_argument("--rejects", default="data/rejected_prices.csv")

    instruments = subparsers.add_parser("import-instruments", help="Import instrument master CSV")
    instruments.add_argument("--csv", required=True)
    instruments.add_argument("--db", default="data/nse_engine.sqlite")
    instruments.add_argument("--source", required=True)

    actions = subparsers.add_parser("import-actions", help="Import corporate actions from CSV")
    actions.add_argument("--csv", required=True)
    actions.add_argument("--db", default="data/nse_engine.sqlite")
    actions.add_argument("--source", required=True)

    args = parser.parse_args()
    with SQLiteStore(args.db) as store:
        if args.command == "import-prices":
            result = import_price_csv(
                args.csv,
                store,
                source=args.source,
                rejected_csv_path=args.rejects,
            )
            print(
                f"Rows seen: {result.rows_seen}; inserted: {result.rows_inserted}; "
                f"rejected: {result.rows_rejected}"
            )
            for error in result.errors[:10]:
                print(error)
        elif args.command == "import-instruments":
            seen, inserted, errors = import_instrument_csv(
                args.csv,
                store,
                source=args.source,
            )
            print(f"Rows seen: {seen}; inserted: {inserted}; rejected: {len(errors)}")
            for error in errors[:10]:
                print(error)
        elif args.command == "import-actions":
            seen, inserted, errors = import_corporate_actions_csv(
                args.csv,
                store,
                source=args.source,
            )
            print(f"Rows seen: {seen}; inserted: {inserted}; rejected: {len(errors)}")
            for error in errors[:10]:
                print(error)


if __name__ == "__main__":
    main()
