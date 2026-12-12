from pathlib import Path
import json
import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV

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
    "F3_Volatilite": groups["volatilite"],
    "F4_EEM_SPY": groups["eem"] + groups["spy"],
    "F5_EEM_SPY_VOL": (
        groups["eem"]
        + groups["spy"]
        + groups["volatilite"]
    ),
    "F6_Toutes": all_features,
    "F7_Moyennes": groups["moyennes"],
    "F8_Correlation": groups["correlation"]
}

results = []
predictions = []

def evaluate(year, name, features, alpha, val, pred):

    actual = val["cible_rendement"].to_numpy()
    pred = np.asarray(pred)

    mse = np.mean((actual - pred)**2)

    results.append({
        "historique": year,
        "configuration": name,
        "nombre_features": len(features),
        "features": ",".join(features),
        "alpha": alpha,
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
        "historique": year,
        "configuration": name,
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

    print(f"\n=== HISTORIQUE {year} ===")

    # Baseline zero
    evaluate(
        year, "F0_Zero", [], None,
        val, np.zeros(len(val))
    )

    # Baseline moyenne historique
    evaluate(
        year, "F0_Moyenne", [], None,
        val, np.full(len(val), y_train.mean())
    )

    for name, features in configurations.items():

        pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("ridge", Ridge())
        ])

        search = GridSearchCV(
            pipeline,
            param_grid={
                "ridge__alpha": [
                    0.1, 1, 10, 100, 1000
                ]
            },
            cv=TimeSeriesSplit(n_splits=5),
            scoring="neg_root_mean_squared_error",
            n_jobs=1
        )

        search.fit(
            train[features],
            y_train
        )

        pred = search.predict(val[features])

        alpha = search.best_params_["ridge__alpha"]

        evaluate(
            year, name, features,
            alpha, val, pred
        )

        print(
            f"{name} | "
            f"alpha={alpha} | "
            f"RMSE={results[-1]['RMSE']:.6f}"
        )

results_df = pd.DataFrame(results).sort_values(
    "RMSE"
)

results_df.to_csv(
    REPORTS / "D05_feature_selection.csv",
    index=False
)

pd.concat(
    predictions,
    ignore_index=True
).to_csv(
    REPORTS / "D05_feature_predictions.csv",
    index=False
)

print("\n=== CLASSEMENT GLOBAL ===")

print(
    results_df[[
        "historique",
        "configuration",
        "nombre_features",
        "alpha",
        "MAE",
        "RMSE",
        "Direction_Accuracy"
    ]].to_string(index=False)
)

print("\nSelection des features terminee.")
