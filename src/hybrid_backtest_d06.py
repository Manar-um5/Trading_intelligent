from pathlib import Path
from itertools import product
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports/experiments/D06"

with open(ROOT / "configs/strategy_d06.json") as f:
    config = json.load(f)

CAPITAL = 100000.0
FEE = 0.0005
SLIPPAGE = 0.0005

STRATEGIES = {
    "S0_Ridge_Logistic_GARCH": (
        "prediction_Ridge", "probabilite_Logistic", "VaR_GARCH"
    ),
    "S1_Prophet_MLP_GARCH": (
        "prediction_Prophet", "probabilite_MLP", "VaR_GARCH"
    ),
    "S2_MLP_MLP_GARCH": (
        "prediction_MLP", "probabilite_MLP", "VaR_GARCH"
    ),
    "S3_MLP_MLP_GRU": (
        "prediction_MLP", "probabilite_MLP", "VaR_GRU"
    ),
    "S4_Hybride_MLP_GRU": (
        "prediction_Hybride", "probabilite_MLP", "VaR_GRU"
    ),
    "S5_MLP_GRU_Sans_Classification": (
        "prediction_MLP", None, "VaR_GRU"
    )
}

raw = pd.read_csv(
    ROOT / "data/raw/EEM_20261114_162515.csv",
    parse_dates=["Date"]
).sort_values("Date")

raw["Open_adj"] = (
    raw["Open"] * raw["Adj Close"] / raw["Close"]
)

raw["date_signal"] = raw["Date"].shift(1)

raw["rendement_verification"] = (
    np.log(raw["Adj Close"] / raw["Adj Close"].shift(1)) * 100
)

assert raw["Date"].is_unique


def charger(split):

    df = pd.read_csv(
        OUT / f"D06_consolidation_{split}.csv",
        parse_dates=["Date"]
    )

    df = df.merge(
        raw[[
            "Date", "date_signal",
            "Open_adj", "Adj Close",
            "rendement_verification"
        ]],
        on="Date",
        validate="one_to_one"
    ).sort_values("Date").reset_index(drop=True)

    assert len(df) == (63 if split == "validation" else 64)
    assert df["Date"].is_unique
    assert (df["date_signal"] < df["Date"]).all()
    assert not df.isna().any().any()

    np.testing.assert_allclose(
        df["rendement_reel"],
        df["rendement_verification"],
        atol=1e-7, rtol=0
    )

    assert (df[["Open_adj", "Adj Close"]] > 0).all().all()

    return df


def backtest(df, name, thresholds=None):

    cash = CAPITAL
    qty = 0.0
    trades = []
    history = []

    for i, row in df.iterrows():

        if name == "Cash":
            invest = False

        elif name == "Buy_and_Hold":
            invest = True

        else:

            ret_col, prob_col, risk_col = STRATEGIES[name]
            p, r, v = thresholds

            invest = (
                row[ret_col] > r
                and row[risk_col] <= v
                and (
                    prob_col is None
                    or row[prob_col] >= p
                )
            )

        action = "HOLD"
        fee = 0.0
        slip = 0.0

        if invest and qty == 0:

            price = row["Open_adj"] * (1 + SLIPPAGE)
            qty = cash / (price * (1 + FEE))
            amount = qty * price
            fee = amount * FEE
            slip = qty * (price - row["Open_adj"])
            cash -= amount + fee
            action = "BUY"

        elif not invest and qty > 0:

            price = row["Open_adj"] * (1 - SLIPPAGE)
            amount = qty * price
            fee = amount * FEE
            slip = qty * (row["Open_adj"] - price)
            cash += amount - fee
            qty = 0.0
            action = "SELL"

        equity = cash + qty * row["Adj Close"]

        assert cash >= -1e-7
        assert qty >= 0
        assert equity > 0

        exposure = qty * row["Adj Close"] / equity

        assert exposure <= 1 + 1e-8

        if action != "HOLD":

            trades.append({
                "Date": row["Date"],
                "date_signal": row["date_signal"],
                "strategie": name,
                "action": action,
                "frais": fee,
                "slippage": slip
            })

        history.append({
            "Date": row["Date"],
            "date_signal": row["date_signal"],
            "strategie": name,
            "action": action,
            "capital": equity,
            "exposition": exposure,
            "frais": fee,
            "slippage": slip
        })

    return pd.DataFrame(history), pd.DataFrame(trades)


def metrics(history):

    equity = np.r_[
        CAPITAL,
        history["capital"].to_numpy()
    ]

    returns = equity[1:] / equity[:-1] - 1

    vol = returns.std(ddof=1)

    sharpe = (
        returns.mean() / vol * np.sqrt(252)
        if vol > 1e-12 else 0.0
    )

    peak = np.maximum.accumulate(equity)
    drawdown = equity / peak - 1

    return {
        "capital_final": equity[-1],
        "rendement_net_pct": (equity[-1] / CAPITAL - 1) * 100,
        "Sharpe": sharpe,
        "volatilite_pct": vol * np.sqrt(252) * 100,
        "max_drawdown_pct": -drawdown.min() * 100,
        "transactions": int((history["action"] != "HOLD").sum()),
        "exposition_pct": history["exposition"].mean() * 100,
        "couts": history["frais"].sum() + history["slippage"].sum()
    }


# Optimisation exclusivement sur validation

validation = charger("validation")

grid = []
selected = []

for name, (_, prob_col, _) in STRATEGIES.items():

    candidates = []

    probabilities = (
        [0.50, 0.55, 0.60]
        if prob_col else [0.0]
    )

    for p, r, v in product(
        probabilities,
        [0.20, 0.30],
        [2.5, 3.5, 4.5]
    ):

        history, _ = backtest(
            validation, name, (p, r, v)
        )

        result = {
            "strategie": name,
            "seuil_proba": p,
            "seuil_rendement": r,
            "seuil_VaR": v,
            **metrics(history)
        }

        grid.append(result)
        candidates.append(result)

    candidates = pd.DataFrame(candidates)

    # Eviter de privilegier une strategie inactive.
    eligible = candidates[
        (candidates["transactions"] >= 4)
        & (candidates["exposition_pct"] >= 5)
    ]

    if eligible.empty:

        best = candidates[
            (candidates["seuil_proba"] == (
                0.55 if prob_col else 0.0
            ))
            & (candidates["seuil_rendement"] == 0.20)
            & (candidates["seuil_VaR"] == 3.5)
        ].iloc[0].to_dict()

        best["selection"] = "fallback_non_robuste"

    else:

        best = eligible.sort_values(
            ["Sharpe", "rendement_net_pct"],
            ascending=False
        ).iloc[0].to_dict()

        best["selection"] = "validation"

    selected.append(best)


pd.DataFrame(grid).to_csv(
    OUT / "D06_optimisation_hybride.csv",
    index=False
)

selection = pd.DataFrame(selected)

selection.to_csv(
    OUT / "D06_strategies_selectionnees.csv",
    index=False
)

print("\n=== SELECTION VALIDATION ===")
print(selection.round(4).to_string(index=False))


# Evaluation avec seuils figes

test = charger("test")

assert validation["Date"].max() < test["Date"].min()

for split, df in [
    ("validation", validation),
    ("test", test)
]:

    results = []
    histories = []
    all_trades = []

    for _, row in selection.iterrows():

        name = row["strategie"]

        thresholds = (
            row["seuil_proba"],
            row["seuil_rendement"],
            row["seuil_VaR"]
        )

        history, trades = backtest(
            df, name, thresholds
        )

        results.append({
            "strategie": name,
            **metrics(history)
        })

        histories.append(history)

        if not trades.empty:
            all_trades.append(trades)

    for name in ["Buy_and_Hold", "Cash"]:

        history, trades = backtest(df, name)

        results.append({
            "strategie": name,
            **metrics(history)
        })

        histories.append(history)

        if not trades.empty:
            all_trades.append(trades)

    summary = pd.DataFrame(results).sort_values(
        "Sharpe", ascending=False
    )

    summary.to_csv(
        OUT / f"D06_comparaison_hybride_{split}.csv",
        index=False
    )

    pd.concat(histories).to_csv(
        OUT / f"D06_backtest_hybride_{split}.csv",
        index=False
    )

    pd.concat(all_trades).to_csv(
        OUT / f"D06_trades_hybride_{split}.csv",
        index=False
    )

    print(f"\n=== RESULTATS {split.upper()} ===")
    print(summary.round(4).to_string(index=False))

print("\nConfigurations evaluees :", len(grid))
print("Strategies comparees : 8")
print("D06 BACKTEST HYBRIDE : OK")
