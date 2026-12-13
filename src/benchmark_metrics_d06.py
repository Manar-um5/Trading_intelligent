from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports/experiments/D06"

CAPITAL = 100000.0
DAYS = 252

history = pd.read_csv(
    OUT / "D06_stress_test_capital.csv",
    parse_dates=["Date", "date_signal"]
)

spy = pd.read_csv(
    ROOT / "data/raw/SPY_20261114_162515.csv",
    parse_dates=["Date"]
).sort_values("Date")

spy["Open_adj"] = (
    spy["Open"] * spy["Adj Close"] / spy["Close"]
)

dates = history[["Date", "date_signal"]].drop_duplicates()

spy = dates.merge(
    spy[["Date", "Open_adj", "Adj Close"]],
    on="Date",
    validate="one_to_one"
).sort_values("Date")

assert len(spy) == 64
assert (spy["date_signal"] < spy["Date"]).all()

benchmarks = []

for scenario, fee, slip in [
    ("Standard", 0.0005, 0.0005),
    ("Couts_doubles", 0.001, 0.001)
]:

    first_open = spy.iloc[0]["Open_adj"]
    price = first_open * (1 + slip)

    qty = CAPITAL / (price * (1 + fee))
    amount = qty * price

    cash = CAPITAL - amount * (1 + fee)

    benchmark = spy[["Date", "date_signal"]].copy()

    benchmark["strategie"] = "Buy_and_Hold_SPY"
    benchmark["scenario"] = scenario
    benchmark["capital"] = cash + qty * spy["Adj Close"]
    benchmark["exposition"] = 1.0
    benchmark["action"] = "HOLD"
    benchmark["frais"] = 0.0
    benchmark["slippage"] = 0.0

    first = benchmark.index[0]

    benchmark.loc[first, "action"] = "BUY"
    benchmark.loc[first, "frais"] = amount * fee
    benchmark.loc[first, "slippage"] = qty * (
        price - first_open
    )

    benchmarks.append(benchmark)

history = pd.concat(
    [history] + benchmarks,
    ignore_index=True
)

results = []

for (scenario, name), df in history.groupby(
    ["scenario", "strategie"]
):

    df = df.sort_values("Date")

    equity = np.r_[CAPITAL, df["capital"].to_numpy()]
    returns = equity[1:] / equity[:-1] - 1

    peaks = np.maximum.accumulate(equity)
    drawdown = equity / peaks - 1

    vol = returns.std(ddof=1)

    sharpe = (
        returns.mean() / vol * np.sqrt(DAYS)
        if vol > 1e-12 else 0.0
    )

    annual_return = (
        (equity[-1] / CAPITAL) ** (DAYS / len(df)) - 1
    ) * 100

    fee = 0.0005 if scenario == "Standard" else 0.001

    traded_notional = df["frais"].sum() / fee

    turnover = (
        traded_notional / equity[1:].mean()
    ) * 100

    underwater = 0
    max_underwater = 0

    for value in drawdown:

        if value < -1e-10:
            underwater += 1
            max_underwater = max(
                max_underwater, underwater
            )
        else:
            underwater = 0

    results.append({
        "scenario": scenario,
        "strategie": name,
        "observations": len(df),
        "capital_final": equity[-1],
        "rendement_net_pct": (
            equity[-1] / CAPITAL - 1
        ) * 100,
        "rendement_annualise_pct": annual_return,
        "volatilite_annualisee_pct": (
            vol * np.sqrt(DAYS) * 100
        ),
        "Sharpe": sharpe,
        "taux_sans_risque_pct": 0.0,
        "max_drawdown_pct": -drawdown.min() * 100,
        "turnover_cumule_pct": turnover,
        "max_sous_sommet_seances": max_underwater,
        "drawdown_non_recouvre": bool(
            drawdown[-1] < -1e-10
        ),
        "transactions": int(
            (df["action"] != "HOLD").sum()
        ),
        "exposition_pct": df["exposition"].mean() * 100,
        "couts": df["frais"].sum() + df["slippage"].sum()
    })

summary = pd.DataFrame(results)

assert len(summary) == 18
assert len(history) == 1152
assert (summary["observations"] == 64).all()

summary.to_csv(
    OUT / "D06_metriques_completes.csv",
    index=False
)

history.to_csv(
    OUT / "D06_backtest_benchmarks.csv",
    index=False
)

print("\n=== METRIQUES COMPLETES D06 ===")

print(summary[[
    "scenario",
    "strategie",
    "capital_final",
    "rendement_net_pct",
    "rendement_annualise_pct",
    "Sharpe",
    "max_drawdown_pct",
    "turnover_cumule_pct",
    "max_sous_sommet_seances"
]].round(4).to_string(index=False))

print("\nBenchmark SPY : OK")
print("Metriques complementaires : OK")
print("Configurations :", len(summary))
print("Observations :", len(history))
print("D06 BENCHMARK ET METRIQUES : OK")
