from pathlib import Path
from datetime import datetime
from uuid import uuid4
import sys
import time
import json
import numpy as np
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    accuracy_score,
    balanced_accuracy_score,
    f1_score
)
from statsmodels.tsa.arima.model import ARIMA

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed"

nom = sys.argv[1]

train = pd.read_csv(DATA / "D05_EEM_train.csv")
val = pd.read_csv(DATA / "D05_EEM_validation.csv")

assert train["date_cible"].max() < val["date_cible"].min()

variables = [
    "rendement",
    "rendement_lag_1",
    "rendement_lag_2",
    "rendement_lag_3",
    "rendement_lag_5",
    "volatilite_5j",
    "volatilite_20j",
    "moyenne_5j",
    "moyenne_20j"
]

X_train = train[variables]
X_val = val[variables]

modeles = {
    "Ridge": make_pipeline(
        StandardScaler(),
        Ridge(alpha=100)
    ),
    "Logistic": make_pipeline(
        StandardScaler(),
        LogisticRegression(
            C=1, max_iter=2000, random_state=42
        )
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=100,
        max_depth=3,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1
    ),
    "MLP": make_pipeline(
        StandardScaler(),
        MLPClassifier(
            hidden_layer_sizes=(32, 16),
            alpha=0.01,
            max_iter=1000,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=20,
            random_state=42
        )
    )
}

debut = time.perf_counter()

predictions = pd.DataFrame({
    "Date": val["date_cible"]
})

if nom in ["Naif", "ARIMA", "Ridge"]:

    y_train = train["cible_rendement"]
    y_val = val["cible_rendement"]

    if nom == "Naif":
        pred = np.full(len(val), y_train.mean())

    elif nom == "ARIMA":

        modele = ARIMA(
            y_train.to_numpy(),
            order=(1, 0, 1)
        ).fit()

        valeurs = []

        for reel in y_val:

            valeurs.append(float(modele.forecast(1)[0]))

            modele = modele.append(
                [float(reel)], refit=False
            )

        pred = np.array(valeurs)

    else:

        modele = modeles[nom]
        modele.fit(X_train, y_train)
        pred = modele.predict(X_val)

    metrics = {
        "RMSE": float(np.sqrt(mean_squared_error(y_val, pred))),
        "MAE": float(mean_absolute_error(y_val, pred))
    }

    predictions["reel"] = y_val
    predictions["prediction"] = pred
    predictions["residu"] = y_val - pred

else:

    y_train = train["cible_direction"]
    y_val = val["cible_direction"]

    modele = modeles[nom]
    modele.fit(X_train, y_train)

    pred = modele.predict(X_val)

    metrics = {
        "Accuracy": float(accuracy_score(y_val, pred)),
        "Balanced_Accuracy": float(
            balanced_accuracy_score(y_val, pred)
        ),
        "F1": float(f1_score(y_val, pred, zero_division=0))
    }

    predictions["reel"] = y_val
    predictions["prediction"] = pred
    predictions["probabilite_hausse"] = (
        modele.predict_proba(X_val)[:, 1]
    )

metrics["modele"] = nom
metrics["temps_secondes"] = time.perf_counter() - debut
metrics["train"] = len(train)
metrics["validation"] = len(val)

stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

output = ROOT / "reports/demo_training" / (
    f"{nom}_{stamp}_{uuid4().hex[:8]}"
)

output.mkdir(parents=True, exist_ok=False)

predictions.to_csv(
    output / "predictions.csv", index=False
)

(output / "metrics.json").write_text(
    json.dumps(metrics, indent=4)
)

print(output)
