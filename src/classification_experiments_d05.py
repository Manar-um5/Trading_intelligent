from pathlib import Path
import json
import warnings
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.exceptions import ConvergenceWarning

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    log_loss
)

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/experiments"
REPORTS = ROOT / "reports/experiments/D05"

REPORTS.mkdir(parents=True, exist_ok=True)

with open(ROOT / "configs/feature_groups_d05.json") as f:
    groups = json.load(f)

configurations = {
    "F1_EEM": groups["eem"],
    "F2_SPY": groups["spy"],
    "F4_EEM_SPY": groups["eem"] + groups["spy"],
    "F5_EEM_SPY_VOL": (
        groups["eem"]
        + groups["spy"]
        + groups["volatilite"]
    ),
    "F6_Toutes": [
        col
        for cols in groups.values()
        for col in cols
    ],
    "F7_Moyennes": groups["moyennes"]
}

results = []
predictions = []


def evaluate(year, name, config, features,
             params, val, proba, cv_brier=None):

    actual = val["cible_direction"].to_numpy()
    proba = np.asarray(proba)

    assert len(actual) == len(proba)
    assert np.isfinite(proba).all()
    assert ((proba >= 0) & (proba <= 1)).all()

    pred = (proba >= 0.5).astype(int)

    results.append({
        "modele": name,
        "historique": year,
        "configuration": config,
        "nombre_features": len(features),
        "features": json.dumps(features),
        "parametres": json.dumps(params),
        "observations": len(actual),
        "CV_Brier": cv_brier,
        "Accuracy": accuracy_score(actual, pred),
        "Balanced_Accuracy": balanced_accuracy_score(
            actual, pred
        ),
        "Precision": precision_score(
            actual, pred, zero_division=0
        ),
        "Recall": recall_score(
            actual, pred, zero_division=0
        ),
        "F1": f1_score(
            actual, pred, zero_division=0
        ),
        "ROC_AUC": roc_auc_score(actual, proba),
        "Brier_Score": brier_score_loss(actual, proba),
        "Log_Loss": log_loss(
            actual, proba, labels=[0, 1]
        )
    })

    predictions.append(pd.DataFrame({
        "Date": val["date_cible"],
        "date_signal": val["Date"],
        "modele": name,
        "historique": year,
        "configuration": config,
        "rendement_reel": val["cible_rendement"],
        "direction_reelle": actual,
        "direction_predite": pred,
        "probabilite_hausse": proba
    }))


def charger(year, split):

    df = pd.read_csv(
        DATA / f"train_{year}"
        / f"D05_EEM_{split}.csv",
        parse_dates=["Date", "date_cible"]
    ).sort_values("date_cible").reset_index(drop=True)

    assert df["date_cible"].is_unique
    assert (df["Date"] < df["date_cible"]).all()

    assert (
        df["cible_direction"]
        == (df["cible_rendement"] > 0).astype(int)
    ).all()

    return df


for year in [2018, 2022, 2024]:

    train = charger(year, "train")
    val = charger(year, "validation")

    assert train["date_cible"].max() < \
           val["date_cible"].min()

    assert len(val) == 63

    y_train = train["cible_direction"]

    print(f"\n=== HISTORIQUE {year} ===", flush=True)

    # Baseline : probabilite historique de hausse
    evaluate(
        year, "Baseline", "Frequence_Hausse",
        [], {}, val,
        np.full(len(val), y_train.mean())
    )

    for config, features in configurations.items():

        X_train = train[features]
        X_val = val[features]

        models = {
            "Logistic": (
                make_pipeline(
                    StandardScaler(),
                    LogisticRegression(
                        max_iter=2000,
                        random_state=42
                    )
                ),
                {
                    "logisticregression__C": [
                        0.01, 0.1, 1, 10, 100
                    ]
                }
            ),

            "RandomForest": (
                RandomForestClassifier(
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
                    MLPClassifier(
                        activation="relu",
                        solver="adam",
                        max_iter=500,
                        early_stopping=False,
                        random_state=42
                    )
                ),
                {
                    "mlpclassifier__hidden_layer_sizes": [
                        (16,), (32,)
                    ],
                    "mlpclassifier__alpha": [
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
                scoring="neg_brier_score",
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

            assert list(search.classes_) == [0, 1]

            proba = search.predict_proba(X_val)[:, 1]

            evaluate(
                year,
                name,
                config,
                features,
                search.best_params_,
                val,
                proba,
                cv_brier=-search.best_score_
            )

            print(
                f"Brier={results[-1]['Brier_Score']:.6f}"
                f" | AUC={results[-1]['ROC_AUC']:.6f}",
                flush=True
            )


resume = pd.DataFrame(results).sort_values(
    ["Brier_Score", "ROC_AUC"],
    ascending=[True, False]
)

assert len(resume) == 57

resume.to_csv(
    REPORTS / "D05_comparaison_classification.csv",
    index=False
)

pred = pd.concat(predictions, ignore_index=True)

assert len(pred) == 3591

assert not pred.duplicated([
    "Date", "modele",
    "historique", "configuration"
]).any()

pred.to_csv(
    REPORTS / "D05_predictions_classification.csv",
    index=False
)

columns = [
    "modele",
    "historique",
    "configuration",
    "nombre_features",
    "Accuracy",
    "Balanced_Accuracy",
    "F1",
    "ROC_AUC",
    "Brier_Score",
    "Log_Loss"
]

print("\n=== TOP 15 CLASSIFICATION ===")
print(
    resume[columns].head(15)
    .round(6).to_string(index=False)
)

print("\n=== MEILLEUR PAR MODELE ===")
print(
    resume.groupby("modele", sort=False)
    .head(1)[columns]
    .round(6).to_string(index=False)
)

print("\nConfigurations :", len(resume))
print("Predictions :", len(pred))
print("D05 CLASSIFICATION : EXPORT OK")
