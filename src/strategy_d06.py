from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"

with open(ROOT / "configs" / "strategy_d06.json") as f:
    config = json.load(f)

# Parametres provisoires a valider
SEUIL_PROBA = config["min_probability_up"]
SEUIL_VAR = config["max_var95_pct"]

# Cout approximatif aller-retour en pourcentage
COUT_TOTAL = 2 * (
    config["transaction_fee"] + config["slippage"]
) * 100

def decision(rendement, probabilite, var95, position, multiplicateur_couts=1):

    conditions = (
        rendement > max(config["min_expected_return_pct"], COUT_TOTAL * multiplicateur_couts)
        and probabilite >= SEUIL_PROBA
        and var95 <= SEUIL_VAR
    )

    if conditions and not position:
        return "BUY"

    if not conditions and position:
        return "SELL"

    return "HOLD"


def charger_previsions():

    predictions = pd.read_csv(
        REPORTS / "D05_predictions_test.csv",
        usecols=[
            "Date",
            "prediction_Ridge",
            "probabilite_hausse_Logistic"
        ],
        parse_dates=["Date"]
    )

    risque = pd.read_csv(
        REPORTS / "D04_previsions_test_final.csv",
        usecols=[
            "Date",
            "volatilite_prevue_pct",
            "VaR_95_pct"
        ],
        parse_dates=["Date"]
    )

    df = predictions.merge(
        risque,
        on="Date",
        how="inner",
        validate="one_to_one"
    )

    if len(df) != len(predictions) or len(df) != len(risque):
        raise ValueError("Dates D04 et D05 non alignees")

    return df.sort_values("Date").reset_index(drop=True)


if __name__ == "__main__":

    print("=== D06 : STRATEGIE ===")
    print("Cout aller-retour :", COUT_TOTAL, "%")
    print("Seuil probabilite :", SEUIL_PROBA)
    print("Seuil VaR :", SEUIL_VAR, "%")

    df = charger_previsions()

    print("Observations :", len(df))
    print(df.head().to_string(index=False))

    print("\nChargement des previsions OK")
