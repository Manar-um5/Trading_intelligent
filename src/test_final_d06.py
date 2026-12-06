from pathlib import Path
import pandas as pd

from strategy_d06 import charger_previsions
from backtest_d06 import backtest, config

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
DATA = ROOT / "data" / "raw"

assert config["parameters_frozen"]

# Previsions du test final D04 et D05
df = charger_previsions()

# Prix historiques EEM
prix = pd.read_csv(
    DATA / "EEM_20261114_162515.csv",
    parse_dates=["Date"]
)

prix = prix.sort_values("Date")

prix["Open_adj"] = (
    prix["Open"] * prix["Adj Close"] / prix["Close"]
)

prix["date_signal"] = prix["Date"].shift(1)

nombre_previsions = len(df)

df = df.merge(
    prix[[
        "Date",
        "date_signal",
        "Open_adj",
        "Adj Close"
    ]],
    on="Date",
    validate="one_to_one"
)

df = df.sort_values("Date").reset_index(drop=True)

assert len(df) == nombre_previsions == 459
assert (df["date_signal"] < df["Date"]).all()
assert df["Date"].min().year == 2025
assert df["Date"].max().year == 2026

# Simulation
historique, trades = backtest(df)

capital_initial = config["initial_capital"]
capital_final = historique["capital"].iloc[-1]

rendement = (
    capital_final / capital_initial - 1
) * 100

# Export
historique.to_csv(
    REPORTS / "D06_backtest_test_final.csv",
    index=False
)

trades.to_csv(
    REPORTS / "D06_trades_test_final.csv",
    index=False
)

# Benchmark Buy and Hold
frais = config["transaction_fee"]
slippage = config["slippage"]

prix_achat = df["Open_adj"].iloc[0] * (1 + slippage)

quantite = capital_initial / (
    prix_achat * (1 + frais)
)

comparaison = pd.DataFrame({
    "Date": df["Date"],
    "Strategie": historique["capital"],
    "Buy_and_Hold": quantite * df["Adj Close"],
    "Cash": capital_initial
})

comparaison.to_csv(
    REPORTS / "D06_comparaison_test_final.csv",
    index=False
)

print("=== D06 : TEST FINAL ===")
print("Observations :", len(df))
print("Capital initial :", capital_initial, "USD")
print("Capital final :", round(capital_final, 2), "USD")
print("Rendement net :", round(rendement, 2), "%")
print("Nombre de transactions :", len(trades))
print("Frais :", round(historique["frais"].sum(), 2))
print("Slippage :", round(historique["slippage"].sum(), 2))

print("\nDistribution des signaux :")
print(historique["signal"].value_counts())

print("\n=== COMPARAISON FINALE ===")

for nom in ["Strategie", "Buy_and_Hold", "Cash"]:

    final = comparaison[nom].iloc[-1]
    performance = (final / capital_initial - 1) * 100

    print(
        nom,
        ":",
        round(final, 2),
        "USD |",
        round(performance, 2),
        "%"
    )

print("\nExport OK")
