from pathlib import Path
from itertools import product
import numpy as np
import pandas as pd
import backtest_d06 as moteur

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "reports/experiments/D06"
OUTPUT.mkdir(parents=True, exist_ok=True)

df = moteur.charger_donnees_validation()

initial = moteur.config["initial_capital"]
N = moteur.config["trading_days_per_year"]

probabilites = [0.50, 0.52, 0.55, 0.58, 0.60]
rendements = [0.2, 0.3, 0.4]
risques = [1.5, 2.0, 2.5, 3.0]

decision_originale = moteur.decision
resultats = []

try:
    for p, r, v in product(
        probabilites, rendements, risques
    ):

        def nouvelle_decision(
            rendement, probabilite, var95,
            position, multiplicateur_couts=1
        ):
            cout = 2 * (
                moteur.config["transaction_fee"]
                + moteur.config["slippage"]
            ) * 100 * multiplicateur_couts

            conditions = (
                rendement > max(r, cout)
                and probabilite >= p
                and var95 <= v
            )

            if conditions and not position:
                return "BUY"

            if not conditions and position:
                return "SELL"

            return "HOLD"

        moteur.decision = nouvelle_decision

        historique, trades = moteur.backtest(df)

        capital = pd.Series(
            [initial] + historique["capital"].tolist()
        )

        ret = capital.pct_change().dropna()
        drawdown = capital / capital.cummax() - 1

        sharpe = (
            (ret.mean() - moteur.config["risk_free_rate"] / N)
            / ret.std() * np.sqrt(N)
            if ret.std() > 0 else np.nan
        )

        resultats.append({
            "Seuil_probabilite": p,
            "Seuil_rendement_pct": r,
            "Seuil_VaR_pct": v,
            "Capital_final": capital.iloc[-1],
            "Rendement_net_pct":
                (capital.iloc[-1] / initial - 1) * 100,
            "Sharpe": sharpe,
            "Max_Drawdown_pct": -drawdown.min() * 100,
            "Volatilite_pct": ret.std() * np.sqrt(N) * 100,
            "Transactions": len(trades),
            "Exposition_pct":
                historique["exposition"].mean() * 100,
            "Couts_totaux":
                historique["frais"].sum()
                + historique["slippage"].sum()
        })

finally:
    moteur.decision = decision_originale

resume = pd.DataFrame(resultats)

assert len(resume) == 60

resume = resume.sort_values(
    "Sharpe", ascending=False, na_position="last"
)

resume.to_csv(
    OUTPUT / "D06_optimisation_seuils_validation.csv",
    index=False
)

print("=== OPTIMISATION D06 ===")
print("Configurations :", len(resume))
print("Seances de validation :", len(df))

print("\n=== TOP 10 PAR SHARPE ===")
print(resume.head(10).round(4).to_string(index=False))

print("\n=== CONFIGURATION ORIGINALE ===")
reference = resume[
    (resume["Seuil_probabilite"] == 0.55)
    & (resume["Seuil_rendement_pct"] == 0.2)
    & (resume["Seuil_VaR_pct"] == 2.0)
]

print(reference.round(4).to_string(index=False))

print("\nExport OK")
