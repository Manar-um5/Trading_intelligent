from pathlib import Path
import pandas as pd
import plotly.express as px

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports/experiments/D06"
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

summary = pd.read_csv(
    OUT / "D06_metriques_completes.csv"
)

history = pd.read_csv(
    OUT / "D06_backtest_benchmarks.csv",
    parse_dates=["Date"]
)

# 1. Comparaison des rendements nets

fig = px.bar(
    summary,
    x="strategie",
    y="rendement_net_pct",
    color="scenario",
    barmode="group",
    title="D06 - Sensibilite aux couts de transaction",
    template="plotly_white"
)

fig.write_html(
    FIG / "D06_stress_test_couts.html"
)

# 2. Evolution du capital

selected = history[
    (history["scenario"] == "Standard")
    & history["strategie"].isin([
        "S5_MLP_GRU_Sans_Classification",
        "Buy_and_Hold",
        "Buy_and_Hold_SPY",
        "Cash"
    ])
].sort_values("Date")

fig = px.line(
    selected,
    x="Date",
    y="capital",
    color="strategie",
    title="D06 - S5 versus benchmarks EEM et SPY",
    template="plotly_white"
)

fig.write_html(
    FIG / "D06_comparaison_benchmarks.html"
)

# 3. Comparaison du risque et du rendement

standard = summary[
    summary["scenario"] == "Standard"
]

fig = px.scatter(
    standard,
    x="max_drawdown_pct",
    y="rendement_net_pct",
    color="strategie",
    hover_data=["Sharpe", "transactions"],
    title="D06 - Compromis rendement et risque",
    template="plotly_white"
)

fig.write_html(
    FIG / "D06_rendement_risque.html"
)

# 4. Comparaison du Sharpe

fig = px.bar(
    summary,
    x="strategie",
    y="Sharpe",
    color="scenario",
    barmode="group",
    title="D06 - Comparaison des ratios de Sharpe",
    template="plotly_white"
)

fig.write_html(
    FIG / "D06_comparaison_sharpe.html"
)

print("4 graphiques interactifs generes : OK")

print("\n=== RESULTATS S5 ET BENCHMARKS ===")

print(summary[
    summary["strategie"].isin([
        "S5_MLP_GRU_Sans_Classification",
        "Buy_and_Hold",
        "Buy_and_Hold_SPY"
    ])
].round(4).to_string(index=False))

print("\nD06 FIGURES : OK")
