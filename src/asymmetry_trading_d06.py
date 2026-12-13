from pathlib import Path
import ast
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "reports/experiments"
OUT = BASE / "D06"

# 1. Reutilisation du moteur D06 sans lancer
# les optimisations ni modifier les anciens resultats.

source = ROOT / "src/hybrid_backtest_d06.py"
tree = ast.parse(source.read_text())

functions = [
    node for node in tree.body
    if isinstance(node, ast.FunctionDef)
    and node.name in ["backtest", "metrics"]
]

assert len(functions) == 2

STRATEGIES = {
    "S5_GARCH": (
        "prediction_MLP", None, "VaR_GARCH"
    ),
    "S5_GJR": (
        "prediction_MLP", None, "VaR_GJR"
    ),
    "S5_GRU": (
        "prediction_MLP", None, "VaR_GRU"
    )
}

CAPITAL = 100000.0
FEE = 0.0005
SLIPPAGE = 0.0005

namespace = {
    "np": np,
    "pd": pd,
    "CAPITAL": CAPITAL,
    "FEE": FEE,
    "SLIPPAGE": SLIPPAGE,
    "STRATEGIES": STRATEGIES
}

module = ast.Module(body=functions, type_ignores=[])
exec(compile(module, str(source), "exec"), namespace)

backtest = namespace["backtest"]
metrics = namespace["metrics"]

# 2. Chargement des seuils selectionnes sur validation

selection = pd.read_csv(
    OUT / "D06_strategies_selectionnees.csv"
)

s5 = selection[
    selection["strategie"] ==
    "S5_MLP_GRU_Sans_Classification"
]

assert len(s5) == 1
s5 = s5.iloc[0]
assert s5["selection"] == "validation"

thresholds = (
    float(s5["seuil_proba"]),
    float(s5["seuil_rendement"]),
    float(s5["seuil_VaR"])
)

assert thresholds == (0.0, 0.2, 2.5)

# 3. Chargement des previsions

df = pd.read_csv(
    OUT / "D06_consolidation_test.csv",
    parse_dates=["Date"]
)

risk = pd.read_csv(
    BASE / "D04/D04_B08_previsions_GARCH_GJR.csv",
    parse_dates=["Date"]
)

assert len(df) == 64
assert df["Date"].is_unique
assert len(risk) == 128

for model in ["GARCH", "GJR-GARCH"]:

    sub = risk[risk["modele"] == model].copy()

    assert len(sub) == 64, model
    assert sub["Date"].is_unique
    assert set(sub["Date"]) == set(df["Date"])

    sub = sub[
        ["Date", "rendement", "VaR_95_pct"]
    ].rename(columns={
        "rendement": "_actual",
        "VaR_95_pct": "_var"
    })

    df = df.merge(
        sub, on="Date", validate="one_to_one"
    )

    np.testing.assert_allclose(
        df["rendement_reel"],
        df["_actual"],
        atol=1e-8, rtol=0
    )

    if model == "GARCH":

        np.testing.assert_allclose(
            df["VaR_GARCH"],
            df["_var"],
            atol=1e-8, rtol=0
        )

    else:
        df["VaR_GJR"] = df["_var"]

    df = df.drop(columns=["_actual", "_var"])

print("Coherence D04-D06 : OK")

# 4. Prix et dates d'execution

raw = pd.read_csv(
    ROOT / "data/raw/EEM_20261114_162515.csv",
    parse_dates=["Date"]
).sort_values("Date")

assert raw["Date"].is_unique

raw["Open_adj"] = (
    raw["Open"] * raw["Adj Close"] / raw["Close"]
)

raw["date_signal"] = raw["Date"].shift(1)

raw["rendement_verification"] = (
    np.log(
        raw["Adj Close"] / raw["Adj Close"].shift(1)
    ) * 100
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

assert len(df) == 64
assert df["Date"].is_unique
assert (df["date_signal"] < df["Date"]).all()
assert not df.isna().any().any()
assert np.isfinite(
    df.select_dtypes(include="number")
).all().all()

assert (df[["Open_adj", "Adj Close"]] > 0).all().all()

np.testing.assert_allclose(
    df["rendement_reel"],
    df["rendement_verification"],
    atol=1e-7, rtol=0
)

# 5. Backtesting avec seuils identiques

results = []
histories = []
all_trades = []

signals = df[[
    "Date", "date_signal",
    "prediction_MLP",
    "VaR_GARCH", "VaR_GJR", "VaR_GRU"
]].copy()

for name, (_, _, risk_col) in STRATEGIES.items():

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

    signals[f"position_{name}"] = (
        (df["prediction_MLP"] > thresholds[1])
        & (df[risk_col] <= thresholds[2])
    ).astype(int)

    signals[f"action_{name}"] = (
        history["action"].to_numpy()
    )

summary = pd.DataFrame(results)

# 6. Reproduction de la strategie S5 originale

reference = pd.read_csv(
    OUT / "D06_backtest_hybride_test.csv",
    parse_dates=["Date"]
)

reference = reference[
    reference["strategie"] ==
    "S5_MLP_GRU_Sans_Classification"
].sort_values("Date").reset_index(drop=True)

gru = histories[2].reset_index(drop=True)

assert len(reference) == len(gru) == 64

np.testing.assert_array_equal(
    reference["Date"], gru["Date"]
)

np.testing.assert_array_equal(
    reference["action"], gru["action"]
)

for col in [
    "capital", "exposition", "frais", "slippage"
]:
    np.testing.assert_allclose(
        reference[col], gru[col],
        atol=1e-7, rtol=1e-10
    )

print("Strategie S5-GRU originale reproduite : OK")

# 7. Mesure de l'impact de l'asymetrie

signals["difference_position_GARCH_GJR"] = (
    signals["position_S5_GARCH"]
    != signals["position_S5_GJR"]
)

signals["difference_action_GARCH_GJR"] = (
    signals["action_S5_GARCH"]
    != signals["action_S5_GJR"]
)

# 8. Export des nouveaux resultats

summary.to_csv(
    OUT / "D06_B08_comparaison_strategies.csv",
    index=False
)

pd.concat(histories, ignore_index=True).to_csv(
    OUT / "D06_B08_backtest.csv",
    index=False
)

trade_columns = [
    "Date", "date_signal", "strategie",
    "action", "frais", "slippage"
]

trades = (
    pd.concat(all_trades, ignore_index=True)
    if all_trades
    else pd.DataFrame(columns=trade_columns)
)

trades.to_csv(
    OUT / "D06_B08_trades.csv",
    index=False
)

signals.to_csv(
    OUT / "D06_B08_comparaison_signaux.csv",
    index=False
)

print("\n=== PROTOCOLE B08 ===")
print("Debut :", df["Date"].min())
print("Fin :", df["Date"].max())
print("Observations :", len(df))
print("Seuils :", thresholds)

print("\n=== COMPARAISON DES STRATEGIES ===")
print(summary.round(4).to_string(index=False))

print("\n=== IMPACT DE L'ASYMETRIE ===")

print(
    "Positions differentes :",
    signals["difference_position_GARCH_GJR"].sum()
)

print(
    "Actions differentes :",
    signals["difference_action_GARCH_GJR"].sum()
)

print("\n=== DATES DES DIFFERENCES ===")

print(
    signals[
        signals["difference_position_GARCH_GJR"]
        | signals["difference_action_GARCH_GJR"]
    ].to_string(index=False, float_format=lambda x: f'{x:.4f}')
)

print("\nD06 B08 ASYMETRIE : OK")
