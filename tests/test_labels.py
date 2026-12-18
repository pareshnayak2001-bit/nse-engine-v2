import pandas as pd
import pytest

from nse_engine.research.labels import add_forward_return_labels


def sample_prices() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "symbol": ["ABC"] * 4,
            "trading_date": ["2026-01-01", "2026-01-02", "2026-01-05", "2026-01-06"],
            "open": [10.0, 11.0, 12.0, 13.0],
            "high": [11.0, 12.0, 13.0, 14.0],
            "low": [9.0, 10.0, 11.0, 12.0],
            "close": [10.5, 11.5, 12.5, 13.5],
        }
    )


def test_signal_enters_next_session_open_and_exits_horizon_close() -> None:
    result = add_forward_return_labels(sample_prices(), {"1s": 2})
    assert result.loc[0, "forward_return_1s"] == pytest.approx(13.5 / 11.0 - 1.0)
    assert pd.isna(result.loc[2, "forward_return_1s"])


def test_execution_costs_reduce_return() -> None:
    gross = add_forward_return_labels(sample_prices(), {"1s": 2})
    net = add_forward_return_labels(
        sample_prices(),
        {"1s": 2},
        buy_cost_bps=10,
        sell_cost_bps=10,
    )
    assert net.loc[0, "forward_return_1s"] < gross.loc[0, "forward_return_1s"]


def test_duplicate_symbol_date_is_rejected() -> None:
    data = pd.concat([sample_prices(), sample_prices().iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError):
        add_forward_return_labels(data, {"1s": 1})


def test_non_positive_price_is_rejected() -> None:
    data = sample_prices()
    data.loc[0, "open"] = 0
    with pytest.raises(ValueError):
        add_forward_return_labels(data, {"1s": 1})
