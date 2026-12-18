from pathlib import Path

import pandas as pd

from nse_engine.ingestion.csv_corporate_actions import import_corporate_actions_csv
from nse_engine.storage.sqlite_store import SQLiteStore


def test_imports_corporate_action_records(tmp_path: Path) -> None:
    source = tmp_path / "actions.csv"
    pd.DataFrame(
        {
            "symbol": ["ABC", "ABC"],
            "action_type": ["split", "dividend"],
            "ex_date": ["2026-01-02", "2026-02-02"],
            "ratio": [2.0, None],
            "cash_amount": [None, 5.0],
        }
    ).to_csv(source, index=False)

    with SQLiteStore(tmp_path / "research.sqlite") as store:
        seen, inserted, errors = import_corporate_actions_csv(
            source,
            store,
            source="test-actions",
        )
        assert seen == 2
        assert inserted == 2
        assert errors == ()
        assert store.count("corporate_actions") == 2
        assert store.count("ingestion_runs") == 1
