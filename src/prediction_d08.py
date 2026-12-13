from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from torch import nn
from scipy.stats import t

from features_d08 import (
    build_features,
    load_latest_pair
)

ROOT = Path(__file__).resolve().parents[1]

REPORTS = ROOT / "reports/experiments"

MLP_PATH = (
    REPORTS / "D05/models/D05_MLP_final.joblib"
)

GRU_PATH = (
    REPORTS / "D04/GRU_2018_final.pt"
)

CALIBRATION_PATH = (
    REPORTS / "D04/D04_GRU_calibration_parametres.csv"
)


class GRUModel(nn.Module):

    def __init__(self, hidden_size):

        super().__init__()

        self.rnn = nn.GRU(
            input_size=1,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.output = nn.Sequential(
            nn.Linear(hidden_size, 1),
            nn.Softplus()
        )

    def forward(self, x):

        out, _ = self.rnn(x)

        return self.output(
            out[:, -1, :]
        ).squeeze(-1) + 1e-6


def predict_mlp(features_df):

    artifact = joblib.load(MLP_PATH)

    model = artifact["model"]
    features = artifact["features"]

    latest = features_df.tail(1)

    if not set(features).issubset(latest.columns):
        raise ValueError("Features MLP manquantes")

    date_signal = latest["Date"].iloc[0]

    if date_signal < pd.Timestamp(
        artifact["fin_entrainement"]
    ):
        raise ValueError("Date anterieure a la fin du training")

    X = latest[features]

    prediction = float(model.predict(X)[0])

    if not np.isfinite(prediction):
        raise ValueError("Prediction MLP invalide")

    return prediction


def predict_gru(features_df):

    checkpoint = torch.load(
        GRU_PATH,
        map_location="cpu",
        weights_only=True
    )

    mean = float(checkpoint["mean"])
    std = float(checkpoint["std"])
    lookback = int(checkpoint["lookback"])
    hidden_size = int(checkpoint["hidden_size"])

    if not np.isfinite(std) or std <= 0:
        raise ValueError("Normalisation GRU invalide")

    returns = features_df["rendement_EEM"].to_numpy()

    if len(returns) < lookback:
        raise ValueError("Historique GRU insuffisant")

    window = returns[-lookback:]

    normalized = (window - mean) / std

    X = torch.tensor(
        normalized,
        dtype=torch.float32
    ).reshape(1, lookback, 1)

    model = GRUModel(hidden_size)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    with torch.no_grad():

        variance = float(model(X).item())

    if not np.isfinite(variance) or variance <= 0:
        raise ValueError("Variance GRU invalide")

    volatility = float(np.sqrt(variance))

    return variance, volatility


def compute_var(volatility):

    calibration = pd.read_csv(
        CALIBRATION_PATH
    ).iloc[0]

    df = float(calibration["df"])
    loc = float(calibration["loc"])
    scale = float(calibration["scale"])

    if df <= 1 or scale <= 0:
        raise ValueError("Calibration invalide")

    var95 = -volatility * t.ppf(
        0.05, df, loc=loc, scale=scale
    )

    var99 = -volatility * t.ppf(
        0.01, df, loc=loc, scale=scale
    )

    if not np.isfinite([var95, var99]).all():
        raise ValueError("VaR invalide")

    if not 0 <= var95 <= var99:
        raise ValueError("Incoherence VaR")

    return float(var95), float(var99)


def generate_prediction(features_df):

    prediction = predict_mlp(features_df)

    variance, volatility = predict_gru(
        features_df
    )

    var95, var99 = compute_var(volatility)

    return {
        "asset": "EEM",
        "date_signal": str(
            features_df["Date"].iloc[-1].date()
        ),
        "horizon": "prochaine_seance",
        "prediction_MLP_pct": prediction,
        "variance_GRU": variance,
        "volatilite_GRU_pct": volatility,
        "VaR_95_pct": var95,
        "VaR_99_pct": var99
    }


if __name__ == "__main__":

    import json

    eem, spy = load_latest_pair()

    features_df = build_features(eem, spy)

    result = generate_prediction(features_df)

    print("\n=== PREDICTION D08 ===")

    print(json.dumps(result, indent=4))

    print("\nINFERENCE MLP + GRU : OK")
