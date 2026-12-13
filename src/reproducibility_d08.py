from pathlib import Path

import numpy as np
import pandas as pd

from features_d08 import build_features
from prediction_d08 import generate_prediction

ROOT = Path(__file__).resolve().parents[1]

eem = pd.read_csv(
    ROOT / "data/raw/EEM_20261114_162515.csv"
)

spy = pd.read_csv(
    ROOT / "data/raw/SPY_20261114_162515.csv"
)

features = build_features(eem, spy)

mlp = pd.read_csv(
    ROOT / "reports/experiments/D05/D05_predictions_test_final.csv",
    parse_dates=["Date", "date_signal"]
)

mlp = mlp[mlp["modele"] == "MLP"].copy()

gru = pd.read_csv(
    ROOT / "reports/experiments/D04/D04_previsions_risques_final.csv",
    parse_dates=["Date"]
)

gru = gru[gru["modele"] == "GRU"].copy()

reference = mlp.merge(
    gru,
    on="Date",
    validate="one_to_one"
)

assert len(reference) == 64

results = []

for _, row in reference.iterrows():

    history = features[
        features["Date"] <= row["date_signal"]
    ].copy()

    assert history["Date"].max() == row["date_signal"]
    assert row["date_signal"] < row["Date"]

    result = generate_prediction(history)

    results.append({
        "Date": row["Date"],
        "date_signal": row["date_signal"],
        "MLP_reference": row["prediction"],
        "MLP_D08": result["prediction_MLP_pct"],
        "GRU_reference": row["variance_prevue"],
        "GRU_D08": result["variance_GRU"],
        "VaR95_reference": row["VaR_95_pct"],
        "VaR95_D08": result["VaR_95_pct"],
        "VaR99_reference": row["VaR_99_pct"],
        "VaR99_D08": result["VaR_99_pct"]
    })

df = pd.DataFrame(results)

output = ROOT / "reports/operations/D08"
output.mkdir(parents=True, exist_ok=True)

checks = []

for metric in ["MLP", "GRU", "VaR95", "VaR99"]:

    df[f"erreur_{metric}"] = (
        df[f"{metric}_reference"]
        - df[f"{metric}_D08"]
    ).abs()

    error = df[f"erreur_{metric}"].max()

    valid = np.allclose(
        df[f"{metric}_reference"],
        df[f"{metric}_D08"],
        atol=1e-5,
        rtol=1e-5
    )

    checks.append(valid)

    print(
        metric,
        "| Erreur maximale :", error,
        "|", "OK" if valid else "ECHEC"
    )

df.to_csv(
    output / "reproductibilite_d08.csv",
    index=False
)

print("Observations comparees :", len(df))

assert all(checks), "Ecart de reproductibilite detecte"

print("REPRODUCTIBILITE D08 : OK")
