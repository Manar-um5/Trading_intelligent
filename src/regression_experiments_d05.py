from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/experiments"
REPORTS = ROOT / "reports/experiments/D05"

REPORTS.mkdir(parents=True, exist_ok=True)

with open(ROOT / "configs/feature_groups_d05.json") as f:
    groups = json.load(f)

all_features = [
    col
    for cols in groups.values()
    for col in cols
]

configurations = {
    "F1_EEM": groups["eem"],
    "F2_SPY": groups["spy"],
    "F4_EEM_SPY": groups["eem"] + groups["spy"],
    "F5_EEM_SPY_VOL": (
        groups["eem"]
        + groups["spy"]
        + groups["volatilite"]
    ),
    "F6_Toutes": all_features,
    "F7_Moyennes": groups["moyennes"]
}

results = []
predictions = []

def evaluate(year, name, config, features,
             params, val, pred, cv_rmse=None):

    actual = val["cible_rendement"].to_numpy()
    pred = np.asarray(pred)

    assert len(actual) == len(pred)
    assert np.isfinite(pred).all()

    mse = np.mean((actual - pred)**2)

    results.append({
        "modele": name,
        "historique": year,
        "configuration": config,
        "nombre_features": len(features),
        "features": json.dumps(features),
        "parametres": json.dumps(params),
        "CV_RMSE": cv_rmse,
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
        "modele": name,
        "historique": year,
        "configuration": config,
        "rendement_reel": actual,
        "prediction": pred
    }))


for year in [2018, 2022, 2024]:

    folder = DATA / f"train_{year}"

    train = pd.read_csv(
        folder / "D05_EEM_train.csv"
    ).sort_values("date_cible")

    val = pd.read_csv(
        folder / "D05_EEM_validation.csv"
    ).sort_values("date_cible")

    assert train["date_cible"].max() < \
           val["date_cible"].min()

    y_train = train["cible_rendement"]

    print(f"\n=== HISTORIQUE {year} ===", flush=True)

    evaluate(
        year, "Baseline", "Zero", [], {},
        val, np.zeros(len(val))
    )

    evaluate(
        year, "Baseline", "Moyenne", [], {},
        val, np.full(len(val), y_train.mean())
    )

    for config, features in configurations.items():

        X_train = train[features]
        X_val = val[features]

        models = {
            "Ridge": (
                make_pipeline(
                    StandardScaler(),
                    Ridge()
                ),
                {
                    "ridge__alpha": [
                        0.1, 1, 10, 100,
                        1000, 10000, 100000
                    ]
                }
            ),

            "RandomForest": (
                RandomForestRegressor(
                    n_estimators=100,
                    random_state=42,
                    n_jobs=1
                ),
                {
                    "max_depth": [2, 3, 5],
                    "min_samples_leaf": [10, 30]
                }
            ),

            "MLP": (
                make_pipeline(
                    StandardScaler(),
                    MLPRegressor(
                        activation="relu",
                        solver="adam",
                        max_iter=500,
                        early_stopping=False,
                        random_state=42
                    )
                ),
                {
                    "mlpregressor__hidden_layer_sizes": [
                        (16,), (32,)
                    ],
                    "mlpregressor__alpha": [
                        0.1, 1.0
                    ]
                }
            )
        }

        for name, (model, grid) in models.items():

            print(
                f"{year} | {config} | {name}",
                flush=True
            )

            search = GridSearchCV(
                model,
                param_grid=grid,
                cv=TimeSeriesSplit(n_splits=3),
                scoring="neg_root_mean_squared_error",
                n_jobs=1,
                error_score="raise"
            )

            with warnings.catch_warnings(record=True) as caught:

                warnings.simplefilter(
                    "always", ConvergenceWarning
                )

                search.fit(X_train, y_train)

            convergence_warnings = sum(
                issubclass(w.category, ConvergenceWarning)
                for w in caught
            )

            if convergence_warnings:
                print(
                    "Warnings convergence :",
                    convergence_warnings
                )

            pred = search.predict(X_val)

            evaluate(
                year,
                name,
                config,
                features,
                search.best_params_,
                val,
                pred,
                cv_rmse=-search.best_score_
            )

            print(
                f"RMSE={results[-1]['RMSE']:.6f} | "
                f"Params={search.best_params_}",
                flush=True
            )

results_df = pd.DataFrame(results).sort_values(
    "RMSE"
)

results_df.to_csv(
    REPORTS / "D05_comparaison_regression.csv",
    index=False
)

pd.concat(
    predictions,
    ignore_index=True
).to_csv(
    REPORTS / "D05_predictions_regression.csv",
    index=False
)

columns = [
    "modele",
    "historique",
    "configuration",
    "nombre_features",
    "MAE",
    "RMSE",
    "Direction_Accuracy"
]

print("\n=== TOP 15 REGRESSION ===")
print(
    results_df[columns].head(15).to_string(index=False)
)

print("\n=== MEILLEUR PAR MODELE ===")
print(
    results_df.groupby("modele", sort=False)
    .head(1)[columns]
    .to_string(index=False)
)

print("\nConfigurations evaluees :", len(results_df))
print("D05 : regression terminee.")
