from pathlib import Path
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge, LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

train = pd.read_csv(DATA / "D05_EEM_train.csv")
val = pd.read_csv(DATA / "D05_EEM_validation.csv")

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

ridge = make_pipeline(
    StandardScaler(),
    Ridge(alpha=100)
)

logistic = make_pipeline(
    StandardScaler(),
    LogisticRegression(
        C=1,
        max_iter=2000,
        random_state=42
    )
)

ridge.fit(X_train, train["cible_rendement"])
logistic.fit(X_train, train["cible_direction"])

resultats = pd.DataFrame({
    "Date": val["date_cible"],
    "prediction_Ridge": ridge.predict(X_val),
    "probabilite_hausse_Logistic":
        logistic.predict_proba(X_val)[:, 1]
})

resultats.to_csv(
    REPORTS / "D06_predictions_validation.csv",
    index=False
)

print("=== D06 : VALIDATION ===")
print("Observations :", len(resultats))
print(resultats.head().to_string(index=False))
print("Export OK")
