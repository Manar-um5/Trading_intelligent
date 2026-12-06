from pathlib import Path
import pandas as pd

from backtest_d06 import (
    backtest,
    charger_donnees_validation,
    config
)

from strategy_d06 import charger_previsions

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

prix = pd.read_csv(
    ROOT / "data/raw/EEM_20261114_162515.csv",
    parse_dates=["Date"]
).sort_values("Date")

prix["Open_adj"] = (
    prix["Open"] * prix["Adj Close"] / prix["Close"]
)

prix["date_signal"] = prix["Date"].shift(1)

test = charger_previsions().merge(
    prix[["Date", "date_signal", "Open_adj", "Adj Close"]],
    on="Date",
    validate="one_to_one"
).sort_values("Date").reset_index(drop=True)

assert len(test) == 459

validation = charger_donnees_validation()

resultats = []

for periode, df in [
    ("validation", validation),
    ("test_final", test)
]:

    for multiplicateur in [1, 2]:

        historique, trades = backtest(
            df,
            multiplicateur_couts=multiplicateur
        )

        initial = config["initial_capital"]
        final = historique["capital"].iloc[-1]

        resultats.append({
            "Periode": periode,
            "Multiplicateur_couts": multiplicateur,
            "Capital_final": final,
            "Rendement_net_pct": (final / initial - 1) * 100,
            "Transactions": len(trades),
            "Frais": historique["frais"].sum(),
            "Slippage": historique["slippage"].sum(),
            "Couts_totaux": (
                historique["frais"].sum()
                + historique["slippage"].sum()
            )
        })

        historique.to_csv(
            REPORTS / f"D06_sensibilite_{periode}_x{multiplicateur}.csv",
            index=False
        )

resume = pd.DataFrame(resultats)

resume.to_csv(
    REPORTS / "D06_sensibilite_couts.csv",
    index=False
)

print("=== D06 : SENSIBILITE AUX COUTS ===")
print(resume.round(4).to_string(index=False))
print("\nExport OK")
