from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import t

ROOT = Path(__file__).resolve().parent.parent
D04 = ROOT / "reports/experiments/D04"
D06 = ROOT / "reports/experiments/D06"
DATA = ROOT / "data/processed/experiments/train_2022"


@pytest.fixture(scope="module")
def predictions():
    return pd.read_csv(
        D04 / "D04_B08_previsions_GARCH_GJR.csv",
        parse_dates=["Date"]
    )


@pytest.fixture(scope="module")
def params():
    return pd.read_csv(
        D04 / "D04_B08_parametres_finaux.csv"
    ).set_index("modele")


@pytest.fixture(scope="module")
def signals():
    return pd.read_csv(
        D06 / "D06_B08_comparaison_signaux.csv",
        parse_dates=["Date", "date_signal"]
    )


@pytest.fixture(scope="module")
def backtests():
    return pd.read_csv(
        D06 / "D06_B08_backtest.csv",
        parse_dates=["Date", "date_signal"]
    )


def check_recurrence(predictions, params, model):
    df = predictions[
        predictions["modele"] == model
    ].sort_values("Date")

    p = params.loc[model]

    h = df["variance_prevue"].to_numpy()
    residuals = df["rendement"].to_numpy()[:-1] - p["mu"]

    expected = (
        p["omega"]
        + p["alpha"] * residuals ** 2
        + p["gamma"] * residuals ** 2 * (residuals < 0)
        + p["beta"] * h[:-1]
    )

    np.testing.assert_allclose(
        h[1:], expected, rtol=1e-7, atol=1e-9
    )

    assert np.isfinite(h).all()
    assert (h > 0).all()


def test_01_garch_recurrence(predictions, params):
    assert params.loc["GARCH", "gamma"] == 0
    check_recurrence(predictions, params, "GARCH")


def test_02_gjr_recurrence(predictions, params):
    check_recurrence(predictions, params, "GJR-GARCH")


def test_03_negative_shock(params):
    p = params.loc["GJR-GARCH"]

    assert p["gamma"] > 0
    assert p["gamma_pvalue"] < 0.05

    shock = 2.0
    previous_variance = 1.0

    positive = (
        p["omega"]
        + p["alpha"] * shock ** 2
        + p["beta"] * previous_variance
    )

    negative = positive + p["gamma"] * shock ** 2

    assert negative > positive

    assert negative - positive == pytest.approx(
        p["gamma"] * shock ** 2
    )


def test_04_var_es_student(predictions, params):
    for model, df in predictions.groupby("modele"):
        p = params.loc[model]
        nu = p["nu"]
        sigma = np.sqrt(df["variance_prevue"])

        assert nu > 2

        for level in [95, 99]:
            probability = 1 - level / 100
            q = t.ppf(probability, nu)
            factor = np.sqrt((nu - 2) / nu)

            expected_var = -(
                p["mu"] + sigma * factor * q
            )

            expected_es = -(
                p["mu"]
                - sigma * factor * t.pdf(q, nu)
                * (nu + q ** 2)
                / ((nu - 1) * probability)
            )

            np.testing.assert_allclose(
                df[f"VaR_{level}_pct"],
                expected_var
            )

            np.testing.assert_allclose(
                df[f"ES_{level}_pct"],
                expected_es
            )


def test_05_risk_order(predictions):
    for level in [95, 99]:
        assert (
            predictions[f"ES_{level}_pct"]
            >= predictions[f"VaR_{level}_pct"]
        ).all()

        expected_hits = (
            predictions["rendement"]
            < -predictions[f"VaR_{level}_pct"]
        )

        np.testing.assert_array_equal(
            predictions[f"exception_{level}"],
            expected_hits
        )

    assert (
        predictions["VaR_99_pct"]
        >= predictions["VaR_95_pct"]
    ).all()

    assert (
        predictions["ES_99_pct"]
        >= predictions["ES_95_pct"]
    ).all()


def test_06_temporal_split():
    train = pd.read_csv(
        DATA / "EEM_train.csv", parse_dates=["Date"]
    )
    val = pd.read_csv(
        DATA / "EEM_validation.csv", parse_dates=["Date"]
    )
    test = pd.read_csv(
        DATA / "EEM_test.csv", parse_dates=["Date"]
    )

    assert train["Date"].max() < val["Date"].min()
    assert val["Date"].max() < test["Date"].min()

    for df in [train, val, test]:
        assert df["Date"].is_monotonic_increasing
        assert not df["Date"].duplicated().any()

    assert len(test) == 64


def test_07_test_calendar(predictions, signals):
    test = pd.read_csv(
        DATA / "EEM_test.csv", parse_dates=["Date"]
    )

    assert len(signals) == 64
    assert not signals["Date"].duplicated().any()
    assert signals["Date"].tolist() == test["Date"].tolist()

    assert set(predictions["modele"]) == {
        "GARCH", "GJR-GARCH"
    }

    for _, df in predictions.groupby("modele"):
        assert len(df) == 64
        assert df["Date"].tolist() == test["Date"].tolist()

        np.testing.assert_allclose(
            df["rendement"], test["rendement"]
        )

    assert (signals["date_signal"] < signals["Date"]).all()

    prices = pd.read_csv(
        ROOT / "data/raw/EEM_20261114_162515.csv",
        parse_dates=["Date"]
    ).sort_values("Date")

    prices["previous_date"] = prices["Date"].shift(1)

    control = signals.merge(
        prices[["Date", "previous_date"]],
        on="Date",
        validate="one_to_one"
    )

    assert len(control) == 64
    assert (
        control["date_signal"] == control["previous_date"]
    ).all()


def test_08_d04_d06_consistency(predictions, signals):
    for model, column in [
        ("GARCH", "VaR_GARCH"),
        ("GJR-GARCH", "VaR_GJR")
    ]:
        df = predictions[
            predictions["modele"] == model
        ]

        merged = signals.merge(
            df[["Date", "VaR_95_pct"]],
            on="Date",
            validate="one_to_one"
        )

        assert len(merged) == 64

        np.testing.assert_allclose(
            merged[column],
            merged["VaR_95_pct"]
        )


def test_09_trading_thresholds(signals):
    for model in ["GARCH", "GJR", "GRU"]:
        expected = (
            (signals["prediction_MLP"] > 0.20)
            & (signals[f"VaR_{model}"] <= 2.50)
        ).astype(int)

        np.testing.assert_array_equal(
            signals[f"position_S5_{model}"],
            expected
        )


def test_10_gru_reproduction(backtests):
    reference = pd.read_csv(
        D06 / "D06_backtest_hybride_test.csv",
        parse_dates=["Date"]
    )

    reference = reference[
        reference["strategie"] == "S5_MLP_GRU_Sans_Classification"
    ].sort_values("Date")

    current = backtests[
        backtests["strategie"] == "S5_GRU"
    ].sort_values("Date")

    assert len(reference) == len(current) == 64
    assert reference["Date"].tolist() == current["Date"].tolist()
    assert reference["action"].tolist() == current["action"].tolist()

    for column in [
        "capital", "exposition", "frais", "slippage"
    ]:
        np.testing.assert_allclose(
            reference[column], current[column]
        )


def test_11_trading_actions(signals):
    for model in ["GARCH", "GJR", "GRU"]:
        position = signals[f"position_S5_{model}"]
        previous = position.shift(1, fill_value=0)

        expected = np.where(
            position > previous, "BUY",
            np.where(position < previous, "SELL", "HOLD")
        )

        np.testing.assert_array_equal(
            signals[f"action_S5_{model}"],
            expected
        )

    assert (
        signals["difference_position_GARCH_GJR"]
        == (
            signals["position_S5_GARCH"]
            != signals["position_S5_GJR"]
        )
    ).all()

    assert (
        signals["difference_action_GARCH_GJR"]
        == (
            signals["action_S5_GARCH"]
            != signals["action_S5_GJR"]
        )
    ).all()


def test_12_financial_metrics(backtests):
    summary = pd.read_csv(
        D06 / "D06_B08_comparaison_strategies.csv"
    ).set_index("strategie")

    trades = pd.read_csv(
        D06 / "D06_B08_trades.csv"
    )

    for strategy, df in backtests.groupby("strategie"):
        df = df.sort_values("Date")
        result = summary.loc[strategy]

        assert len(df) == 64
        assert (df["capital"] > 0).all()
        assert df["exposition"].between(0, 1).all()

        final = df["capital"].iloc[-1]
        net_return = (final / 100000 - 1) * 100

        equity = np.r_[100000.0, df["capital"]]
        drawdown = 1 - equity / np.maximum.accumulate(equity)

        transactions = trades[
            trades["strategie"] == strategy
        ]

        costs = (
            transactions["frais"]
            + transactions["slippage"]
        ).sum()

        assert result["capital_final"] == pytest.approx(final)
        assert result["rendement_net_pct"] == pytest.approx(net_return)
        assert result["max_drawdown_pct"] == pytest.approx(
            drawdown.max() * 100
        )
        assert result["transactions"] == len(transactions)
        assert result["couts"] == pytest.approx(costs)
        assert result["exposition_pct"] == pytest.approx(
            df["exposition"].mean() * 100
        )
