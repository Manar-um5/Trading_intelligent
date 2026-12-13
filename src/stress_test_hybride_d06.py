from pathlib import Path
import ast
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports/experiments/D06"

# Charger uniquement la partie du moteur avant optimisation.
source = (ROOT / "src/hybrid_backtest_d06.py").read_text()

marker = "# Optimisation exclusivement sur validation"

assert marker in source

definitions = source.split(marker, 1)[0]

engine = {
    "__file__": str(ROOT / "src/hybrid_backtest_d06.py")
}

exec(
    compile(
        ast.parse(definitions),
        "hybrid_backtest_d06.py",
        "exec"
    ),
    engine
)

selection = pd.read_csv(
    OUT / "D06_strategies_selectionnees.csv"
)

test = engine["charger"]("test")

reference = pd.read_csv(
    OUT / "D06_comparaison_hybride_test.csv"
).set_index("strategie")

results = []
histories = []

scenarios = {
    "Standard": (0.0005, 0.0005),
    "Couts_doubles": (0.001, 0.001)
}

for scenario, (fee, slip) in scenarios.items():

    engine["FEE"] = fee
    engine["SLIPPAGE"] = slip

    strategies = [
        (
            row["strategie"],
            (
                row["seuil_proba"],
                row["seuil_rendement"],
                row["seuil_VaR"]
            )
        )
        for _, row in selection.iterrows()
    ]

    strategies += [
        ("Buy_and_Hold", None),
        ("Cash", None)
    ]

    for name, thresholds in strategies:

        history, trades = engine["backtest"](
            test, name, thresholds
        )

        metrics = engine["metrics"](history)

        # Reproduire les resultats standards.
        if scenario == "Standard":

            np.testing.assert_allclose(
                metrics["capital_final"],
                reference.loc[name, "capital_final"],
                atol=1e-6,
                rtol=0
            )

        results.append({
            "scenario": scenario,
            "strategie": name,
            "frais_pct": fee * 100,
            "slippage_pct": slip * 100,
            "cout_transaction_pct": (fee + slip) * 100,
            **metrics
        })

        history["scenario"] = scenario
        histories.append(history)

summary = pd.DataFrame(results)
capital = pd.concat(histories, ignore_index=True)

assert len(summary) == 16
assert len(capital) == 1024

standard = capital[
    capital["scenario"] == "Standard"
].reset_index(drop=True)

stress = capital[
    capital["scenario"] == "Couts_doubles"
].reset_index(drop=True)

# Les decisions doivent rester identiques.
pd.testing.assert_frame_equal(
    standard[["Date", "strategie", "action"]],
    stress[["Date", "strategie", "action"]]
)

summary.to_csv(
    OUT / "D06_stress_test_couts.csv",
    index=False
)

capital.to_csv(
    OUT / "D06_stress_test_capital.csv",
    index=False
)

print("\n=== STRESS TEST DES COUTS ===")

print(summary[[
    "scenario",
    "strategie",
    "capital_final",
    "rendement_net_pct",
    "Sharpe",
    "max_drawdown_pct",
    "transactions",
    "couts"
]].round(4).to_string(index=False))

print("\n=== STRATEGIE S5 ===")

print(summary[
    summary["strategie"].str.startswith("S5")
].round(4).to_string(index=False))

print("\nReproduction des capitaux standards : OK")
print("Conservation des decisions : OK")
print("Configurations :", len(summary))
print("Observations :", len(capital))
print("D06 STRESS TEST : OK")
