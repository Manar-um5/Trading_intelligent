from pathlib import Path
import json
import logging
import numpy as np
import pandas as pd

from prophet import Prophet

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/experiments"
REPORTS = ROOT / "reports/experiments/D03"

REPORTS.mkdir(parents=True, exist_ok=True)

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

with open(ROOT / "configs/feature_groups_d05.json") as f:
    groups = json.load(f)

configurations = {
    "F0_Sans_features": [],
    "F2_SPY": groups["spy"],
    "F4_EEM_SPY": groups["eem"] + groups["spy"],
    "F7_Moyennes": groups["moyennes"]
}

results = []
predictions = []

for year in [2018, 2022, 2024]:

    folder = DATA / f"train_{year}"

    train = pd.read_csv(
        folder / "D05_EEM_train.csv"
    )

    val = pd.read_csv(
        folder / "D05_EEM_validation.csv"
    )

    assert train["date_cible"].max() < \
           val["date_cible"].min()

    print(f"\n=== HISTORIQUE {year} ===")

    for name, features in configurations.items():

        train_prophet = train[
            ["date_cible", "cible_rendement"] + features
        ].rename(columns={
            "date_cible": "ds",
            "cible_rendement": "y"
        })

        train_prophet["ds"] = pd.to_datetime(
            train_prophet["ds"]
        )

        model = Prophet(
            growth="flat",
            daily_seasonality=False,
            weekly_seasonality=True,
            yearly_seasonality=False,
            uncertainty_samples=0
        )

        for feature in features:
            model.add_regressor(
                feature,
                prior_scale=0.1,
                standardize=True
            )

        model.fit(train_prophet, seed=42)

        future = val[
            ["date_cible"] + features
        ].rename(columns={
            "date_cible": "ds"
        })

        future["ds"] = pd.to_datetime(
            future["ds"]
        )

        forecast = model.predict(future)

        pred = forecast["yhat"].to_numpy()
        actual = val["cible_rendement"].to_numpy()

        assert np.isfinite(pred).all()

        mse = np.mean((actual - pred)**2)

        results.append({
            "modele": "Prophet",
            "historique": year,
            "configuration": name,
            "nombre_features": len(features),
            "observations": len(actual),
            "MAE": np.mean(np.abs(actual - pred)),
            "MSE": mse,
            "RMSE": np.sqrt(mse),
            "Direction_Accuracy": np.mean(
                (actual > 0) == (pred > 0)
            )
        })

        predictions.append(pd.DataFrame({
            "Date": val["date_cible"],
            "modele": "Prophet",
            "historique": year,
            "configuration": name,
            "rendement_reel": actual,
            "prediction": pred
        }))

        print(
            f"{name} | "
            f"RMSE={results[-1]['RMSE']:.6f} | "
            f"MAE={results[-1]['MAE']:.6f}"
        )

results_df = pd.DataFrame(results).sort_values("RMSE")

results_df.to_csv(
    REPORTS / "D03_comparaison_prophet.csv",
    index=False
)

pd.concat(
    predictions,
    ignore_index=True
).to_csv(
    REPORTS / "D03_predictions_prophet.csv",
    index=False
)

print("\n=== CLASSEMENT PROPHET ===")
print(results_df.to_string(index=False))

print("\nExperiences Prophet terminees.")
