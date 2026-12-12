from pathlib import Path
import json
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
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
MODELS = REPORTS / "models"

MODELS.mkdir(parents=True, exist_ok=True)

comparison = pd.read_csv(
    REPORTS / "D05_comparaison_classification.csv"
)

# Selection exclusivement sur validation
selection = (
    comparison[
        comparison["modele"].isin([
            "Logistic", "RandomForest", "MLP"
        ])
    ]
    .sort_values(
        ["Brier_Score", "ROC_AUC"],
        ascending=[True, False]
    )
    .groupby("modele", sort=False)
    .head(1)
    .reset_index(drop=True)
)

assert len(selection) == 3

selection.to_csv(
    REPORTS / "D05_selection_classification_finale.csv",
    index=False
)

print("=== SELECTION SUR VALIDATION ===")

print(selection[[
    "modele",
    "historique",
    "configuration",
    "Brier_Score",
    "ROC_AUC",
    "parametres"
]].to_string(index=False))

results = []
predictions = []
reference = None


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


def evaluate(name, year, config, test, proba):

    actual = test["cible_direction"].to_numpy()
    proba = np.asarray(proba)

    assert np.isfinite(proba).all()
    assert ((proba >= 0) & (proba <= 1)).all()

    pred = (proba >= 0.5).astype(int)

    results.append({
        "modele": name,
        "historique": year,
        "configuration": config,
        "observations": len(actual),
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
        "Date": test["date_cible"],
        "date_signal": test["Date"],
        "modele": name,
        "historique": year,
        "configuration": config,
        "rendement_reel": test["cible_rendement"],
        "direction_reelle": actual,
        "direction_predite": pred,
        "probabilite_hausse": proba
    }))


for _, row in selection.iterrows():

    name = row["modele"]
    year = int(row["historique"])
    config = row["configuration"]

    features = json.loads(row["features"])
    params = json.loads(row["parametres"])

    train = charger(year, "train")
    val = charger(year, "validation")
    test = charger(year, "test")

    history = pd.concat(
        [train, val], ignore_index=True
    )

    assert history["date_cible"].is_unique
    assert history["date_cible"].is_monotonic_increasing

    assert train["date_cible"].max() < \
           val["date_cible"].min()

    assert history["date_cible"].max() < \
           test["date_cible"].min()

    assert history["date_cible"].max() <= \
           test["Date"].min()

    assert len(test) == 64

    cols = [
        "Date",
        "date_cible",
        "cible_rendement",
        "cible_direction"
    ]

    if reference is None:
        reference = test[cols].copy()
    else:
        pd.testing.assert_frame_equal(
            reference, test[cols]
        )

    if name == "Logistic":

        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(
                max_iter=2000,
                random_state=42
            )
        )

    elif name == "RandomForest":

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=1
        )

    elif name == "MLP":

        params[
            "mlpclassifier__hidden_layer_sizes"
        ] = tuple(
            params[
                "mlpclassifier__hidden_layer_sizes"
            ]
        )

        model = make_pipeline(
            StandardScaler(),
            MLPClassifier(
                activation="relu",
                solver="adam",
                max_iter=500,
                early_stopping=False,
                random_state=42
            )
        )

    else:
        raise ValueError(name)

    model.set_params(**params)

    with warnings.catch_warnings(record=True) as caught:

        warnings.simplefilter(
            "always", ConvergenceWarning
        )

        model.fit(
            history[features],
            history["cible_direction"]
        )

    convergence_warnings = sum(
        issubclass(w.category, ConvergenceWarning)
        for w in caught
    )

    assert list(model.classes_) == [0, 1]

    proba = model.predict_proba(
        test[features]
    )[:, 1]

    evaluate(
        name, year, config, test, proba
    )

    joblib.dump({
        "model": model,
        "features": features,
        "historique": year,
        "configuration": config,
        "parametres": params,
        "fin_entrainement": history[
            "date_cible"
        ].max()
    }, MODELS / f"D05_{name}_classifier_final.joblib")

    print(f"\n=== {name} ===")
    print("Historique :", year)
    print("Configuration :", config)
    print("Parametres :", params)
    print("Train + Validation :", len(history))
    print("Test :", len(test))
    print("Warnings convergence :", convergence_warnings)
    print("Fin entrainement :", history["date_cible"].max())
    print("Debut test :", test["date_cible"].min())


# Baseline probabiliste commune
train = charger(2018, "train")
val = charger(2018, "validation")
test = charger(2018, "test")

history = pd.concat(
    [train, val], ignore_index=True
)

assert history["date_cible"].max() <= test["Date"].min()

pd.testing.assert_frame_equal(
    reference, test[cols]
)

evaluate(
    "Baseline",
    2018,
    "Frequence_Hausse",
    test,
    np.full(
        len(test),
        history["cible_direction"].mean()
    )
)

resume = pd.DataFrame(results).sort_values(
    "Brier_Score"
)

pred = pd.concat(
    predictions, ignore_index=True
)

assert len(resume) == 4
assert len(pred) == 256

assert not pred.duplicated([
    "Date", "modele"
]).any()

resume.to_csv(
    REPORTS / "D05_classification_test_final.csv",
    index=False
)

pred.to_csv(
    REPORTS / "D05_predictions_classification_test_final.csv",
    index=False
)

print("\n=== CLASSIFICATION TEST FINAL ===")

print(
    resume.round(6).to_string(index=False)
)

print("\nPredictions exportees :", len(pred))
print("Modeles sauvegardes :", MODELS)
print("D05 CLASSIFICATION FINALE : EXPORT OK")
