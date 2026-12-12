from pathlib import Path
import json
import numpy as np
import pandas as pd

from prophet import Prophet
from prophet.serialize import model_to_json, model_from_json

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "data/processed/experiments/train_2024"
REPORTS = ROOT / "reports/experiments/D03"

REPORTS.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "moyenne_5j",
    "moyenne_20j"
]

train = pd.read_csv(DATA / "D05_EEM_train.csv")
val = pd.read_csv(DATA / "D05_EEM_validation.csv")
test = pd.read_csv(DATA / "D05_EEM_test.csv")

history = pd.concat(
    [train, val],
    ignore_index=True
).sort_values("date_cible")

test = test.sort_values("date_cible")

assert history["date_cible"].max() < \
       test["date_cible"].min()

assert (history["Date"] < history["date_cible"]).all()
assert (test["Date"] < test["date_cible"]).all()

training = history[
    ["date_cible", "cible_rendement"] + FEATURES
].rename(columns={
    "date_cible": "ds",
    "cible_rendement": "y"
})

training["ds"] = pd.to_datetime(training["ds"])

model = Prophet(
    growth="flat",
    daily_seasonality=False,
    weekly_seasonality=True,
    yearly_seasonality=False,
    uncertainty_samples=0
)

for feature in FEATURES:
    model.add_regressor(
        feature,
        prior_scale=0.1,
        standardize=True
    )

print("Reentrainement Prophet...")
print("Train + validation :", len(training))

model.fit(training, seed=42)

future = test[
    ["date_cible"] + FEATURES
].rename(columns={
    "date_cible": "ds"
})

future["ds"] = pd.to_datetime(future["ds"])

forecast = model.predict(future)

pred = forecast["yhat"].to_numpy()
actual = test["cible_rendement"].to_numpy()

assert np.isfinite(pred).all()

results = []

def evaluate(name, prediction):

    prediction = np.asarray(prediction)

    mse = np.mean((actual - prediction)**2)

    results.append({
        "modele": name,
        "observations": len(actual),
        "MAE": np.mean(np.abs(actual - prediction)),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "Direction_Accuracy": np.mean(
            (actual > 0) == (prediction > 0)
        )
    })

baseline_zero = np.zeros(len(test))

baseline_mean = np.full(
    len(test),
    history["cible_rendement"].mean()
)

evaluate("Prophet_2024_F7", pred)
evaluate("Baseline_Zero", baseline_zero)
evaluate("Baseline_Moyenne_2024", baseline_mean)

results_df = pd.DataFrame(results)

results_df.to_csv(
    REPORTS / "D03_comparaison_test_final.csv",
    index=False
)

pd.DataFrame({
    "Date": test["date_cible"],
    "date_signal": test["Date"],
    "rendement_reel": actual,
    "prediction_prophet": pred,
    "prediction_baseline_zero": baseline_zero,
    "prediction_baseline_moyenne": baseline_mean
}).to_csv(
    REPORTS / "D03_predictions_test_final.csv",
    index=False
)

# Sauvegarder le modele
model_path = REPORTS / "prophet_2024_final.json"

model_path.write_text(
    model_to_json(model),
    encoding="utf-8"
)

# Verifier le rechargement du modele
loaded_model = model_from_json(
    model_path.read_text(encoding="utf-8")
)

loaded_pred = loaded_model.predict(
    future
)["yhat"].to_numpy()

assert np.allclose(pred, loaded_pred)

config = {
    "modele": "Prophet",
    "historique": 2024,
    "configuration": "F7_Moyennes",
    "features": FEATURES,
    "selection_metric": "RMSE",
    "validation_rmse": 2.151900,
    "train_validation_size": len(history),
    "test_size": len(test),
    "train_start": history["date_cible"].min(),
    "train_end": history["date_cible"].max(),
    "test_start": test["date_cible"].min(),
    "test_end": test["date_cible"].max(),
    "growth": "flat",
    "weekly_seasonality": True,
    "yearly_seasonality": False,
    "daily_seasonality": False,
    "regressor_prior_scale": 0.1,
    "seed": 42
}

with open(
    ROOT / "configs/prophet_final_d03.json", "w"
) as f:
    json.dump(config, f, indent=4)

print("\n=== D03 : TEST FINAL ===")
print(results_df.to_string(index=False))

print("\nModele sauvegarde :", model_path)
print("Rechargement du modele : OK")
print("D03 : evaluation finale terminee.")
