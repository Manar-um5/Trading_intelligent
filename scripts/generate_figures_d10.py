from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.dates as mdates

ROOT = Path(__file__).resolve().parent.parent
EXP = ROOT / "reports" / "experiments"
OUT = ROOT / "reports" / "final" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.figsize": (11, 5),
    "font.size": 10,
    "axes.titlesize": 13,
    "axes.labelsize": 11,
    "axes.grid": True,
    "grid.alpha": 0.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

COLORS = {
    "GARCH": "#245B89",
    "GJR-GARCH": "#E28A32",
    "GRU": "#32936F",
    "S5_GARCH": "#245B89",
    "S5_GJR": "#E28A32",
    "S5_GRU": "#32936F",
}

TEST = "Test : 03/08/2026 - 30/10/2026 (64 séances)"
VAL = "Validation : mai - juillet 2026 (63 séances)"

generated = []

def load(d, name):
    df = pd.read_csv(EXP / d / name)
    if "Date" in df.columns:
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date")
    return df

def save(fig, name):
    path = OUT / name
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    generated.append(name)
    print("OK :", name)

def bars(df, label, metric, title, name, subtitle):
    df = df.sort_values(metric)
    fig, ax = plt.subplots()
    values = df[metric].to_numpy()
    positions = np.arange(len(df))

    ax.barh(positions, values, color="#3976A8")
    ax.set_yticks(positions)
    ax.set_yticklabels(df[label].astype(str))
    ax.invert_yaxis()
    ax.set_xlabel(metric)
    ax.set_title(title + "\n" + subtitle)
    ax.margins(x=0.18)

    for i, value in enumerate(values):
        ax.text(value, i, f"  {value:.4f}", va="center")

    save(fig, name)

def dates(ax):
    ax.xaxis.set_major_locator(
        mdates.AutoDateLocator()
    )
    ax.xaxis.set_major_formatter(
        mdates.DateFormatter("%d/%m")
    )

# D03 : MODELES STATISTIQUES

df = load("D03", "D03_comparaison_globale.csv")

best = df.loc[
    df.groupby("modele")["RMSE"].idxmin()
].copy()

best["label"] = (
    best["modele"].astype(str)
    + " / "
    + best["historique"].astype(str)
)

bars(
    best, "label", "RMSE",
    "D03 - Meilleure configuration par modèle",
    "D03_01_comparaison_validation.png", VAL
)

df = load("D03", "D03_predictions_test_final.csv")
assert len(df) == 64

fig, ax = plt.subplots()

ax.plot(
    df["Date"], df["rendement_reel"],
    label="Rendement réel", color="#657786",
    linewidth=1.2
)

ax.plot(
    df["Date"], df["prediction_prophet"],
    label="Prophet", color="#245B89",
    linewidth=1.7
)

ax.axhline(0, color="black", linewidth=0.8)
ax.set_ylabel("Rendement (%)")
ax.set_title("D03 - Prévisions Prophet\n" + TEST)
ax.legend()
dates(ax)

save(fig, "D03_02_prophet_test.png")

# D04 : VOLATILITE ET RISQUE

df = load("D04", "D04_comparaison_globale.csv")

best = df.loc[
    df.groupby("modele")["QLIKE"].idxmin()
].copy()

best["label"] = (
    best["modele"].astype(str)
    + " / "
    + best["historique"].astype(str)
)

bars(
    best, "label", "QLIKE",
    "D04 - Comparaison des modèles de volatilité",
    "D04_01_qlike_validation.png", VAL
)

risk = load(
    "D04", "D04_B08_previsions_GARCH_GJR.csv"
)

gru = load(
    "D04", "D04_previsions_risques_final.csv"
)

gru = gru[gru["modele"] == "GRU"]

risk = pd.concat(
    [risk, gru], ignore_index=True
)

assert risk.groupby("modele").size().eq(64).all()

fig, ax = plt.subplots()

for model, group in risk.groupby("modele"):
    group = group.sort_values("Date")

    ax.plot(
        group["Date"],
        group["volatilite_prevue_pct"],
        label=model,
        color=COLORS.get(model)
    )

ax.set_ylabel("Volatilité prévue (%)")
ax.set_title("D04 - Volatilité conditionnelle\n" + TEST)
ax.legend()
dates(ax)

save(fig, "D04_02_volatilite_test.png")

for level in [95, 99]:
    fig, ax = plt.subplots()

    actual = risk[
        risk["modele"] == "GARCH"
    ].sort_values("Date")

    ax.plot(
        actual["Date"], actual["rendement"],
        color="#888888", alpha=0.7,
        label="Rendement réel"
    )

    for model, group in risk.groupby("modele"):
        group = group.sort_values("Date")

        ax.plot(
            group["Date"],
            -group[f"VaR_{level}_pct"],
            label=f"Seuil VaR {model}",
            color=COLORS.get(model)
        )

    ax.set_ylabel("Rendement / seuil de perte (%)")
    ax.set_title(f"D04 - VaR à {level} %\n" + TEST)
    ax.legend(ncol=2)
    dates(ax)

    save(fig, f"D04_03_VaR_{level}.png")

df = load(
    "D04", "D04_B08_backtesting_VaR_ES.csv"
)

fig, axes = plt.subplots(1, 2, figsize=(11, 5))

for ax, level in zip(axes, [95, 99]):
    sub = df[df["niveau"] == level]
    x = np.arange(len(sub))

    ax.bar(
        x - 0.18, sub["VaR_moyenne_pct"],
        width=0.36, label="VaR"
    )

    ax.bar(
        x + 0.18, sub["ES_moyen_pct"],
        width=0.36, label="ES"
    )

    ax.set_xticks(x)
    ax.set_xticklabels(sub["modele"])
    ax.set_title(f"Niveau {level} %")
    ax.set_ylabel("Perte moyenne estimée (%)")
    ax.legend()

fig.suptitle("D04 - Asymétrie et mesures de risque\n" + TEST)

save(fig, "D04_04_asymetrie_risque.png")

# D05 : FEATURES ET MACHINE LEARNING

df = load("D05", "D05_feature_selection.csv")
df = df[df["historique"] == 2018]

bars(
    df, "configuration", "RMSE",
    "D05 - Comparaison des configurations de features",
    "D05_01_features.png", VAL + " | Historique 2018"
)

df = load("D05", "D05_comparaison_test_final.csv")

bars(
    df, "modele", "RMSE",
    "D05 - Performances de régression",
    "D05_02_regression_test.png", TEST
)

df = load("D05", "D05_classification_test_final.csv")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, metric in zip(
    axes, ["Brier_Score", "ROC_AUC"]
):
    ax.bar(
        df["modele"], df[metric],
        color="#3976A8"
    )

    ax.set_title(metric)
    ax.tick_params(axis="x", rotation=25)

    if metric == "ROC_AUC":
        ax.axhline(
            0.5, color="red",
            linestyle="--",
            label="Référence aléatoire"
        )
        ax.set_ylim(0, 1)
        ax.legend()

fig.suptitle("D05 - Classification directionnelle\n" + TEST)

save(fig, "D05_03_classification_test.png")

# D06 : BACKTESTING

df = load("D06", "D06_backtest_benchmarks.csv")
df = df[df["scenario"] == "Standard"]

assert df.groupby("strategie").size().eq(64).all()

fig, ax = plt.subplots()

for strategy, group in df.groupby("strategie"):
    ax.plot(
        group["Date"], group["capital"],
        label=strategy
    )

ax.axhline(
    100000, color="black",
    linestyle="--", linewidth=0.8
)

ax.set_ylabel("Capital (USD)")
ax.set_title("D06 - Stratégies et benchmarks\n" + TEST)
ax.legend(fontsize=7, ncol=2)
dates(ax)

save(fig, "D06_01_capital_test.png")

df = load("D06", "D06_B08_backtest.csv")

fig, ax = plt.subplots()

for strategy, group in df.groupby("strategie"):
    group = group.sort_values("Date")

    ax.plot(
        group["Date"], group["capital"],
        label=strategy,
        color=COLORS.get(strategy)
    )

ax.set_ylabel("Capital (USD)")
ax.set_title("D06 - Impact de l'asymétrie sur S5\n" + TEST)
ax.legend()
dates(ax)

save(fig, "D06_02_capital_asymetrie.png")

fig, ax = plt.subplots()

for strategy, group in df.groupby("strategie"):
    group = group.sort_values("Date")

    capital = group["capital"].to_numpy()
    peak = np.maximum.accumulate(
        np.r_[100000, capital]
    )[1:]

    drawdown = 100 * (capital / peak - 1)

    ax.plot(
        group["Date"], drawdown,
        label=strategy,
        color=COLORS.get(strategy)
    )

ax.set_ylabel("Drawdown (%)")
ax.set_title("D06 - Drawdown des stratégies S5\n" + TEST)
ax.legend()
dates(ax)

save(fig, "D06_03_drawdown_asymetrie.png")

df = load(
    "D06", "D06_B08_comparaison_strategies.csv"
)

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5))

metrics = [
    ("rendement_net_pct", "Rendement net (%)"),
    ("exposition_pct", "Exposition (%)"),
    ("couts", "Coûts (USD)")
]

for ax, (metric, label) in zip(axes, metrics):
    ax.bar(
        df["strategie"], df[metric],
        color=[
            COLORS.get(s, "#3976A8")
            for s in df["strategie"]
        ]
    )

    ax.set_title(label)
    ax.tick_params(axis="x", rotation=20)

fig.suptitle("D06 - Comparaison contrôlée S5\n" + TEST)

save(fig, "D06_04_comparaison_asymetrie.png")

df = load("D06", "D06_stress_test_couts.csv")

df = df[
    df["strategie"].str.startswith("S5")
].sort_values("cout_transaction_pct")

fig, ax = plt.subplots()

ax.plot(
    df["cout_transaction_pct"],
    df["rendement_net_pct"],
    marker="o", color="#245B89"
)

ax.set_xlabel("Coût par transaction (%)")
ax.set_ylabel("Rendement net (%)")
ax.set_title("D06 - Sensibilité de S5-GRU aux coûts\n" + TEST)

save(fig, "D06_05_sensibilite_couts.png")

print("\nGENERATION TERMINEE")
print("Nombre de graphiques :", len(generated))
print("Dossier :", OUT)
