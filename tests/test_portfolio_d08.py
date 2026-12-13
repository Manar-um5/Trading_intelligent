import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src")
)

import portfolio_d08 as p


@pytest.fixture
def portfolio(tmp_path, monkeypatch):

    monkeypatch.setattr(
        p, "STATE", tmp_path / "portfolio_state.json"
    )

    monkeypatch.setattr(p, "OUT", tmp_path)

    return p.load_state()


def test_initial_capital(portfolio):

    assert portfolio["cash"] == 100000
    assert portfolio["quantity"] == 0
    assert portfolio["pending"] is None
    assert portfolio["history"] == []


def test_persistence(portfolio):

    portfolio["cash"] = 95000

    p.save_state(portfolio)

    assert p.load_state() == portfolio


@pytest.mark.parametrize("action", ["BUY", "SELL", "HOLD"])
def test_transaction(portfolio, action):

    if action == "SELL":
        portfolio["cash"] = 0
        portfolio["quantity"] = 1000

    portfolio["pending"] = {
        "date_execution_cible": "2020-01-03",
        "date_signal": "2020-01-02",
        "run_id": "synthetic_test",
        "timestamp_utc": "2020-01-02T22:00:00+00:00",
        "signal": action,
        "prediction_MLP_pct": 0.3,
        "VaR_95_pct": 2.0
    }

    eem = pd.DataFrame([{
        "Date": "2020-01-03",
        "Open": 100.0,
        "Close": 102.0,
        "Adj Close": 102.0
    }])

    p.settle_pending(portfolio, eem)

    assert len(portfolio["history"]) == 1
    assert portfolio["pending"] is None
    assert portfolio["cash"] >= 0

    row = portfolio["history"][0]

    assert row["capital"] > 0
    assert 0 <= row["exposition"] <= 1.00000001

    if action == "BUY":
        assert portfolio["quantity"] > 0
        assert row["frais"] > 0
        assert row["slippage"] > 0

    elif action == "SELL":
        assert portfolio["quantity"] == 0
        assert row["frais"] > 0

    else:
        assert row["capital"] == 100000
        assert row["frais"] == 0

    # Une seconde execution ne doit pas creer de doublon.
    p.settle_pending(portfolio, eem)

    assert len(portfolio["history"]) == 1
