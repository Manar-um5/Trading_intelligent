from pathlib import Path
import numpy as np
import pandas as pd

from backtest_d06 import config

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

INITIAL = config["initial_capital"]
N = config["trading_days_per_year"]
RF = config["risk_free_rate"]


def calculer_metriques(capital):

    valeurs = np.concatenate([
        [INITIAL],
        capital.to_numpy(dtype=float)
    ])

    rendements = pd.Series(valeurs).pct_change().dropna()

    rendement_total = valeurs[-1] / INITIAL - 1

    rendement_annuel = (
        (valeurs[-1] / INITIAL) **
        (N / len(rendements)) - 1
    )

    volatilite = rendements.std() * np.sqrt(N)

    sharpe = (
        (rendements.mean() - RF / N)
        / rendements.std() * np.sqrt(N)
        if rendements.std() > 0 else np.nan
    )

    serie = pd.Series(valeurs)

    drawdown = serie / serie.cummax() - 1

    quantile = rendements.quantile(0.05)

    var95 = max(0, -quantile)

    k = max(1, int(np.ceil(len(rendements) * 0.05)))
    es95 = max(0, -rendements.nsmallest(k).mean())

    return {
        "Capital_final": valeurs[-1],
        "Rendement_total_pct": rendement_total * 100,
        "Rendement_annualise_pct": rendement_annuel * 100,
        "Volatilite_annualisee_pct": volatilite * 100,
        "Sharpe": sharpe,
        "Max_Drawdown_pct": -drawdown.min() * 100,
        "VaR_95_pct": var95 * 100,
        "ES_95_pct": es95 * 100,
        "Pire_journee_pct": rendements.min() * 100
    }


for periode in ["validation", "test_final"]:

    comparaison = pd.read_csv(
        REPORTS / f"D06_comparaison_{periode}.csv"
    )

    historique = pd.read_csv(
        REPORTS / f"D06_backtest_{periode}.csv"
    )

    trades = pd.read_csv(
        REPORTS / f"D06_trades_{periode}.csv"
    )

    resultats = []

    for nom in ["Strategie", "Buy_and_Hold", "Cash"]:

        ligne = {
            "Strategie": nom,
            **calculer_metriques(comparaison[nom])
        }

        resultats.append(ligne)

    resume = pd.DataFrame(resultats)

    resume.to_csv(
        REPORTS / f"D06_metriques_{periode}.csv",
        index=False
    )

    turnover = (
        trades["montant"].sum()
        / historique["capital"].mean()
    ) * 100

    print(f"\n=== D06 : METRIQUES {periode.upper()} ===")

    print(resume.round(4).to_string(index=False))

    print("\n--- Activite de notre strategie ---")

    print("Transactions :", len(trades))

    print("Turnover cumule (%) :", round(turnover, 2))

    print(
        "Exposition moyenne (%) :",
        round(historique["exposition"].mean() * 100, 2)
    )

    print(
        "Frais totaux :",
        round(historique["frais"].sum(), 2)
    )

    print(
        "Slippage total :",
        round(historique["slippage"].sum(), 2)
    )

print("\nExport OK")
