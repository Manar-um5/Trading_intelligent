from pathlib import Path
import json
import pandas as pd

from strategy_d06 import decision

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
DATA = ROOT / "data" / "raw"

with open(ROOT / "configs" / "strategy_d06.json") as f:
    config = json.load(f)


def charger_donnees_validation():

    predictions = pd.read_csv(
        REPORTS / "D06_predictions_validation.csv",
        parse_dates=["Date"]
    )

    risque = pd.read_csv(
        REPORTS / "D06_risque_validation.csv",
        parse_dates=["Date"]
    )

    prix = pd.read_csv(
        DATA / "EEM_20261114_162515.csv",
        parse_dates=["Date"]
    )

    # Prix ajustes coherents avec les rendements
    prix["Open_adj"] = (
        prix["Open"] * prix["Adj Close"] / prix["Close"]
    )

    prix = prix.sort_values("Date")
    prix["date_signal"] = prix["Date"].shift(1)

    df = predictions.merge(
        risque, on="Date", validate="one_to_one"
    )

    df = df.merge(
        prix[["Date", "date_signal", "Open_adj", "Adj Close"]],
        on="Date",
        validate="one_to_one"
    )

    assert len(df) == len(predictions) == len(risque)
    assert (df["date_signal"] < df["Date"]).all()

    return df.sort_values("Date").reset_index(drop=True)


def backtest(df, multiplicateur_couts=1):

    capital_initial = config["initial_capital"]
    cash = capital_initial
    quantite = 0.0

    frais = config["transaction_fee"] * multiplicateur_couts
    slippage = config["slippage"] * multiplicateur_couts

    historique = []
    trades = []

    for _, ligne in df.iterrows():

        ouverture = ligne["Open_adj"]
        cloture = ligne["Adj Close"]

        signal = decision(
            ligne["prediction_Ridge"],
            ligne["probabilite_hausse_Logistic"],
            ligne["VaR_95_pct"],
            quantite > 0,
            multiplicateur_couts
        )

        commission = 0.0
        cout_slippage = 0.0

        if signal == "BUY" and quantite == 0:

            prix_execution = ouverture * (1 + slippage)

            budget = cash * config["max_exposure"]

            quantite = budget / (
                prix_execution * (1 + frais)
            )

            montant = quantite * prix_execution
            commission = montant * frais

            cout_slippage = quantite * (
                prix_execution - ouverture
            )

            cash -= montant + commission

            trades.append({
                "date_signal": ligne["date_signal"],
                "Date": ligne["Date"],
                "action": "BUY",
                "prix_execution": prix_execution,
                "quantite": quantite,
                "montant": montant,
                "frais": commission,
                "slippage": cout_slippage
            })

        elif signal == "SELL" and quantite > 0:

            prix_execution = ouverture * (1 - slippage)

            montant = quantite * prix_execution
            commission = montant * frais

            cout_slippage = quantite * (
                ouverture - prix_execution
            )

            cash += montant - commission

            trades.append({
                "date_signal": ligne["date_signal"],
                "Date": ligne["Date"],
                "action": "SELL",
                "prix_execution": prix_execution,
                "quantite": quantite,
                "montant": montant,
                "frais": commission,
                "slippage": cout_slippage
            })

            quantite = 0.0

        valeur_position = quantite * cloture
        capital = cash + valeur_position

        exposition = (
            valeur_position / capital
            if capital > 0 else 0
        )

        assert cash >= -1e-8
        assert quantite >= 0
        assert exposition <= 1 + 1e-8

        historique.append({
            "Date": ligne["Date"],
            "signal": signal,
            "cash": cash,
            "quantite": quantite,
            "capital": capital,
            "exposition": exposition,
            "frais": commission,
            "slippage": cout_slippage
        })

    colonnes_trades = [
        "date_signal", "Date", "action",
        "prix_execution", "quantite",
        "montant", "frais", "slippage"
    ]

    return (
        pd.DataFrame(historique),
        pd.DataFrame(trades, columns=colonnes_trades)
    )


if __name__ == "__main__":

    df = charger_donnees_validation()

    historique, trades = backtest(df)

    historique.to_csv(
        REPORTS / "D06_backtest_validation.csv",
        index=False
    )

    trades.to_csv(
        REPORTS / "D06_trades_validation.csv",
        index=False
    )

    capital_initial = config["initial_capital"]
    capital_final = historique["capital"].iloc[-1]

    rendement = (
        capital_final / capital_initial - 1
    ) * 100

    print("=== D06 : BACKTEST VALIDATION ===")
    print("Observations :", len(historique))
    print("Capital initial :", capital_initial, "USD")
    print("Capital final :", round(capital_final, 2), "USD")
    print("Rendement net :", round(rendement, 2), "%")
    print("Nombre de transactions :", len(trades))
    print("Frais totaux :", round(historique["frais"].sum(), 2))
    print("Slippage total :", round(historique["slippage"].sum(), 2))

    print("\nDistribution des signaux :")
    print(historique["signal"].value_counts())

    print("\nExport OK")
