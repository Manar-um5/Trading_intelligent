from pathlib import Path
import pandas as pd
import numpy as np

BASE = Path("reports/experiments")
OUT = BASE / "D06"
OUT.mkdir(exist_ok=True, parents=True)

def load(file):
    return pd.read_csv(BASE / file)

def select(df, row):
    for col in ["modele", "historique", "configuration"]:
        df = df[df[col].astype(str) == str(row[col])]
    return df.copy()

def merge(base, df, source, target, actual):
    df = df[["Date", source, actual]].copy()
    df.columns = ["Date", target, "_actual"]

    assert df["Date"].is_unique
    assert set(base["Date"]) == set(df["Date"])

    base = base.merge(
        df, on="Date", validate="one_to_one"
    )

    np.testing.assert_allclose(
        base["rendement_reel"],
        base["_actual"],
        atol=1e-8, rtol=0
    )

    return base.drop(columns="_actual")

reg_selection = load("D05/D05_selection_finale.csv")
cls_selection = load("D05/D05_selection_classification_finale.csv")

prophet_selection = load(
    "D03/D03_comparaison_prophet.csv"
).sort_values("RMSE").iloc[0]

print("Prophet validation :", prophet_selection.to_dict())

for split in ["validation", "test"]:

    if split == "validation":

        prophet = select(
            load("D03/D03_predictions_prophet.csv"),
            prophet_selection
        )

        base = prophet[[
            "Date", "rendement_reel", "prediction"
        ]].rename(columns={
            "prediction": "prediction_Prophet"
        })

        reg = load("D05/D05_predictions_regression.csv")
        cls = load("D05/D05_predictions_classification.csv")
        risk = load("D06/D06_risques_validation.csv")

        actual_risk = "rendement_reel"

    else:

        base = load(
            "D03/D03_predictions_test_final.csv"
        )[[
            "Date", "rendement_reel", "prediction_prophet"
        ]].rename(columns={
            "prediction_prophet": "prediction_Prophet"
        })

        reg = load("D05/D05_predictions_test_final.csv")
        cls = load("D05/D05_predictions_classification_test_final.csv")
        risk = load("D04/D04_previsions_risques_final.csv")

        actual_risk = "rendement"

    for name in ["Ridge", "RandomForest", "MLP"]:

        row = reg_selection[
            reg_selection["modele"] == name
        ].iloc[0]

        df = select(reg, row)

        base = merge(
            base, df, "prediction",
            f"prediction_{name}", "rendement_reel"
        )

    for name in ["Logistic", "RandomForest", "MLP"]:

        row = cls_selection[
            cls_selection["modele"] == name
        ].iloc[0]

        df = select(cls, row)

        base = merge(
            base, df, "probabilite_hausse",
            f"probabilite_{name}", "rendement_reel"
        )

    for name in ["GARCH", "GRU"]:

        df = risk[risk["modele"] == name]

        base = merge(
            base, df, "VaR_95_pct",
            f"VaR_{name}", actual_risk
        )

    base = base.sort_values("Date").reset_index(drop=True)

    base["prediction_Hybride"] = (
        base["prediction_Prophet"]
        + base["prediction_MLP"]
    ) / 2

    assert len(base) == (
        63 if split == "validation" else 64
    )

    assert base["Date"].is_unique
    assert not base.isna().any().any()
    assert np.isfinite(
        base.select_dtypes(include="number")
    ).all().all()

    base.to_csv(
        OUT / f"D06_consolidation_{split}.csv",
        index=False
    )

    print(f"\n=== {split.upper()} ===")
    print("Dimensions :", base.shape)
    print("Debut :", base["Date"].min())
    print("Fin :", base["Date"].max())
    print(base.describe().round(4).to_string())

print("\nCONSOLIDATION D06 : OK")
