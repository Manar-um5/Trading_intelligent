from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/experiments"
REPORTS = ROOT / "reports/experiments/D05"
MODELS = REPORTS / "models"

MODELS.mkdir(parents=True, exist_ok=True)

comparaison = pd.read_csv(
    REPORTS / "D05_comparaison_regression.csv"
)

selection = (
    comparaison[
        comparaison["modele"].isin(
            ["MLP", "RandomForest", "Ridge"]
        )
    ]
    .sort_values("RMSE")
    .groupby("modele", sort=False)
    .head(1)
)

selection.to_csv(
    REPORTS / "D05_selection_finale.csv",
    index=False
)

results = []
predictions = []
reference_dates = None


def evaluate(name, year, config, test, pred):

    actual = test["cible_rendement"].to_numpy()
    pred = np.asarray(pred)

    assert len(actual) == len(pred)
    assert np.isfinite(pred).all()

    mse = np.mean((actual - pred)**2)

    results.append({
        "modele": name,
        "historique": year,
        "configuration": config,
        "observations": len(actual),
        "MAE": np.mean(np.abs(actual - pred)),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "Direction_Accuracy": np.mean(
            (actual > 0) == (pred > 0)
        )
    })

    predictions.append(pd.DataFrame({
        "Date": test["date_cible"],
        "date_signal": test["Date"],
        "modele": name,
        "historique": year,
        "configuration": config,
        "rendement_reel": actual,
        "prediction": pred
    }))


def charger(year, split):

    df = pd.read_csv(
        DATA / f"train_{year}"
        / f"D05_EEM_{split}.csv",
        parse_dates=["Date", "date_cible"]
    ).sort_values("date_cible").reset_index(drop=True)

    assert df["date_cible"].is_unique
    assert (df["Date"] < df["date_cible"]).all()

    return df


for _, row in selection.iterrows():

    name = row["modele"]
    year = int(row["historique"])
    config = row["configuration"]

    features = json.loads(row["features"])
    params = json.loads(row["parametres"])

    assert not set(features).intersection({
        "Date", "date_cible",
        "cible_rendement", "cible_direction"
    })

    train = charger(year, "train")
    val = charger(year, "validation")
    test = charger(year, "test")

    assert train["date_cible"].max() < \
           val["date_cible"].min()

    assert val["date_cible"].max() < \
           test["date_cible"].min()

    assert len(test) == 64

    dates = test["date_cible"].tolist()

    if reference_dates is None:
        reference_dates = dates
    else:
        assert dates == reference_dates

    history = pd.concat(
        [train, val], ignore_index=True
    ).sort_values("date_cible")

    assert history["date_cible"].is_unique

    assert history["date_cible"].max() <= \
           test["Date"].min()

    if name == "Ridge":

        model = make_pipeline(
            StandardScaler(),
            Ridge()
        )

    elif name == "RandomForest":

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=1
        )

    elif name == "MLP":

        model = make_pipeline(
            StandardScaler(),
            MLPRegressor(
                activation="relu",
                solver="adam",
                max_iter=500,
                early_stopping=False,
                random_state=42
            )
        )

        params[
            "mlpregressor__hidden_layer_sizes"
        ] = tuple(params[
            "mlpregressor__hidden_layer_sizes"
        ])

    else:
        raise ValueError(name)

    model.set_params(**params)

    model.fit(
        history[features],
        history["cible_rendement"]
    )

    pred = model.predict(test[features])

    evaluate(
        name, year, config, test, pred
    )

    joblib.dump({
        "model": model,
        "features": features,
        "historique": year,
        "configuration": config,
        "parametres": params,
        "fin_entrainement":
            str(history["date_cible"].max())
    }, MODELS / f"D05_{name}_final.joblib")

    print(f"\n=== {name} ===")
    print("Historique :", year)
    print("Configuration :", config)
    print("Parametres :", params)
    print("Train + Validation :", len(history))
    print("Test :", len(test))
    print("Fin entrainement :",
          history["date_cible"].max())
    print("Debut test :",
          test["date_cible"].min())


# Baselines communes : historique 2018
train = charger(2018, "train")
val = charger(2018, "validation")
test = charger(2018, "test")

assert test["date_cible"].tolist() == reference_dates

history = pd.concat(
    [train, val], ignore_index=True
)

evaluate(
    "Baseline_Zero", 2018, "Zero",
    test, np.zeros(len(test))
)

evaluate(
    "Baseline_Moyenne", 2018, "Moyenne",
    test,
    np.full(
        len(test),
        history["cible_rendement"].mean()
    )
)

resume = pd.DataFrame(results).sort_values("RMSE")

resume.to_csv(
    REPORTS / "D05_comparaison_test_final.csv",
    index=False
)

pred = pd.concat(predictions, ignore_index=True)

assert len(pred) == 320
assert not pred.duplicated(
    ["Date", "modele"]
).any()

pred.to_csv(
    REPORTS / "D05_predictions_test_final.csv",
    index=False
)

print("\n=== D05 : COMPARAISON TEST FINAL ===")
print(resume.round(6).to_string(index=False))

print("\nPredictions exportees :", len(pred))
print("Modeles sauvegardes :", MODELS)
print("D05 : EXPORT OK")
