from pathlib import Path
import pandas as pd
import numpy as np

from backtest_d06 import (
    charger_donnees_validation,
    backtest,
    config
)

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

df = charger_donnees_validation()

capital_initial = config["initial_capital"]

historique, trades = backtest(df)

# Buy and Hold avec frais et slippage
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

resultats = []

for nom in ["Strategie", "Buy_and_Hold", "Cash"]:

    capital_final = comparaison[nom].iloc[-1]

    rendement = (
        capital_final / capital_initial - 1
    ) * 100

    resultats.append({
        "Strategie": nom,
        "Capital_initial": capital_initial,
        "Capital_final": capital_final,
        "Rendement_net_pct": rendement
    })

resume = pd.DataFrame(resultats)

comparaison.to_csv(
    REPORTS / "D06_comparaison_validation.csv",
    index=False
)

resume.to_csv(
    REPORTS / "D06_resultats_validation.csv",
    index=False
)

print("=== D06 : COMPARAISON VALIDATION ===")
print(resume.round(2).to_string(index=False))
print("\nExport OK")
