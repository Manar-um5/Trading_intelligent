from pathlib import Path
import pandas as pd
import importlib

moteur = importlib.import_module("backtest_d06")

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

validation = moteur.charger_donnees_validation()

decision_originale = moteur.decision

def decision_fixe(
    rendement, probabilite, var95,
    position, multiplicateur_couts=1
):
    return decision_originale(
        rendement, probabilite, var95,
        position, 1
    )

moteur.decision = decision_fixe

resultats = []

try:
    for periode, df in [
        ("validation", validation),
        ("test_final", test)
    ]:

        signaux_reference = None

        for mult in [1, 2]:

            historique, trades = moteur.backtest(
                df,
                multiplicateur_couts=mult
            )

            if mult == 1:
                signaux_reference = historique["signal"].tolist()
            else:
                assert historique["signal"].tolist() == signaux_reference

            initial = moteur.config["initial_capital"]
            final = historique["capital"].iloc[-1]

            resultats.append({
                "Periode": periode,
                "Couts": mult,
                "Capital_final": final,
                "Rendement_net_pct": (
                    final / initial - 1
                ) * 100,
                "Transactions": len(trades),
                "Couts_totaux": (
                    historique["frais"].sum()
                    + historique["slippage"].sum()
                )
            })

finally:
    moteur.decision = decision_originale

resume = pd.DataFrame(resultats)

resume.to_csv(
    REPORTS / "D06_sensibilite_signaux_fixes.csv",
    index=False
)

print("=== D06 : COUTS A SIGNAUX IDENTIQUES ===")
print(resume.round(4).to_string(index=False))
print("Export OK")
