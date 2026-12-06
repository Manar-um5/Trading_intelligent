from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures_D06"

FIGURES.mkdir(exist_ok=True)

plt.style.use("ggplot")


def sauvegarder(nom):
    plt.tight_layout()
    plt.savefig(
        FIGURES / nom,
        dpi=200,
        bbox_inches="tight"
    )
    plt.close()
    print("Graphique genere :", nom)


# G01 et G02 : Evolution du capital

for periode, numero in [
    ("validation", "01"),
    ("test_final", "02")
]:

    df = pd.read_csv(
        REPORTS / f"D06_comparaison_{periode}.csv",
        parse_dates=["Date"]
    )

    plt.figure(figsize=(12, 6))

    for nom in ["Strategie", "Buy_and_Hold", "Cash"]:
        plt.plot(
            df["Date"],
            df[nom],
            label=nom
        )

    plt.title(f"Evolution du capital - {periode}")
    plt.xlabel("Date")
    plt.ylabel("Capital (USD)")
    plt.legend()

    sauvegarder(f"G{numero}_capital_{periode}.png")


# G03 : Drawdown

df = pd.read_csv(
    REPORTS / "D06_comparaison_test_final.csv",
    parse_dates=["Date"]
)

plt.figure(figsize=(12, 6))

for nom in ["Strategie", "Buy_and_Hold", "Cash"]:

    maximum = df[nom].cummax().clip(lower=100000)

    drawdown = (
        df[nom] / maximum - 1
    ) * 100

    plt.plot(
        df["Date"],
        drawdown,
        label=nom
    )

plt.title("Drawdown - Test final")
plt.xlabel("Date")
plt.ylabel("Drawdown (%)")
plt.legend()

sauvegarder("G03_drawdown_test_final.png")


# G04 : Exposition au marche

hist = pd.read_csv(
    REPORTS / "D06_backtest_test_final.csv",
    parse_dates=["Date"]
)

plt.figure(figsize=(12, 5))

plt.step(
    hist["Date"],
    hist["exposition"] * 100,
    where="post"
)

plt.title("Exposition au marche - Test final")
plt.xlabel("Date")
plt.ylabel("Exposition (%)")
plt.ylim(-5, 105)

sauvegarder("G04_exposition.png")


# G05 : Sensibilite aux couts

adaptatif = pd.read_csv(
    REPORTS / "D06_sensibilite_couts.csv"
)

fixe = pd.read_csv(
    REPORTS / "D06_sensibilite_signaux_fixes.csv"
)

periodes = ["validation", "test_final"]

normal = []
double_adaptatif = []
double_fixe = []

for periode in periodes:

    a = adaptatif[
        adaptatif["Periode"] == periode
    ]

    f = fixe[
        fixe["Periode"] == periode
    ]

    normal.append(
        a.loc[
            a["Multiplicateur_couts"] == 1,
            "Rendement_net_pct"
        ].iloc[0]
    )

    double_adaptatif.append(
        a.loc[
            a["Multiplicateur_couts"] == 2,
            "Rendement_net_pct"
        ].iloc[0]
    )

    double_fixe.append(
        f.loc[
            f["Couts"] == 2,
            "Rendement_net_pct"
        ].iloc[0]
    )

x = np.arange(len(periodes))
w = 0.25

plt.figure(figsize=(10, 6))

plt.bar(x-w, normal, w, label="Couts normaux")
plt.bar(x, double_adaptatif, w, label="Doubles adaptatifs")
plt.bar(x+w, double_fixe, w, label="Doubles fixes")

plt.xticks(x, periodes)
plt.axhline(0, linewidth=1)
plt.ylabel("Rendement net (%)")
plt.title("Sensibilite aux couts de transaction")
plt.legend()

sauvegarder("G05_sensibilite_couts.png")


# G06 : Signaux BUY et SELL

prix = pd.read_csv(
    ROOT / "data/raw/EEM_20261114_162515.csv",
    parse_dates=["Date"]
)

prix = prix.merge(
    hist[["Date"]],
    on="Date"
).sort_values("Date")

trades = pd.read_csv(
    REPORTS / "D06_trades_test_final.csv",
    parse_dates=["Date"]
)

buy = trades[trades["action"] == "BUY"]
sell = trades[trades["action"] == "SELL"]

plt.figure(figsize=(14, 6))

plt.plot(
    prix["Date"],
    prix["Adj Close"],
    label="EEM - Cloture ajustee"
)

plt.scatter(
    buy["Date"],
    buy["prix_execution"],
    marker="^",
    color="green",
    s=75,
    label="BUY"
)

plt.scatter(
    sell["Date"],
    sell["prix_execution"],
    marker="v",
    color="red",
    s=75,
    label="SELL"
)

plt.title("Signaux et prix d'execution - Test final")
plt.xlabel("Date")
plt.ylabel("Prix ajuste (USD)")
plt.legend()

sauvegarder("G06_signaux_trading.png")

print("\n=== 6 GRAPHIQUES D06 GENERES ===")
