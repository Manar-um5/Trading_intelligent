from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch

from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from scipy.stats import t
from arch import arch_model

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/experiments"
REPORTS = ROOT / "reports/experiments/D06"
REPORTS.mkdir(parents=True, exist_ok=True)

LOOKBACK = 20
EPOCHS = 50
HIDDEN_SIZE = 32
SEED = 42

torch.set_num_threads(2)


def charger(year, split):

    df = pd.read_csv(
        DATA / f"train_{year}" / f"EEM_{split}.csv",
        parse_dates=["Date"]
    ).sort_values("Date").reset_index(drop=True)

    assert df["Date"].is_unique
    assert np.isfinite(df["rendement"]).all()

    return df


# ==========================================
# 1. GARCH : calibration sur TRAIN uniquement
# ==========================================

train = charger(2022, "train")
val = charger(2022, "validation")

assert train["Date"].max() < val["Date"].min()

r_train = train["rendement"].astype(float)
r_val = val["rendement"].to_numpy(dtype=float)

fit = arch_model(
    r_train,
    mean="Constant",
    vol="GARCH",
    p=1,
    q=1,
    dist="t"
).fit(disp="off")

assert fit.convergence_flag == 0

mu = float(fit.params["mu"])
omega = float(fit.params["omega"])
alpha = float(fit.params["alpha[1]"])
beta = float(fit.params["beta[1]"])
nu = float(fit.params["nu"])

assert nu > 2

h = float(fit.conditional_volatility.iloc[-1] ** 2)
last_residual = float(r_train.iloc[-1] - mu)

forecasts = []

for actual in r_val:

    h = max(
        omega + alpha * last_residual**2 + beta * h,
        1e-8
    )

    forecasts.append(h)

    last_residual = actual - mu

sigma = np.sqrt(forecasts)

z = t.ppf(0.05, nu) * np.sqrt((nu - 2) / nu)

garch = pd.DataFrame({
    "Date": val["Date"],
    "modele": "GARCH",
    "historique": 2022,
    "rendement_reel": r_val,
    "variance_prevue": forecasts,
    "volatilite_prevue_pct": sigma,
    "VaR_95_pct": -(mu + sigma * z)
})

print("GARCH validation : OK", flush=True)


# ==========================================
# 2. GRU
# ==========================================

class GRUModel(nn.Module):

    def __init__(self):

        super().__init__()

        self.rnn = nn.GRU(
            input_size=1,
            hidden_size=HIDDEN_SIZE,
            batch_first=True
        )

        self.output = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, 1),
            nn.Softplus()
        )

    def forward(self, x):

        out, _ = self.rnn(x)

        return self.output(
            out[:, -1, :]
        ).squeeze(-1) + 1e-6


def entrainer(returns):

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    mean = returns.mean()
    std = max(returns.std(), 1e-8)

    X, y = [], []

    for i in range(LOOKBACK, len(returns)):

        X.append(
            (returns[i-LOOKBACK:i] - mean) / std
        )

        y.append(returns[i] ** 2)

    X = torch.tensor(
        np.array(X), dtype=torch.float32
    ).unsqueeze(-1)

    y = torch.tensor(
        np.array(y), dtype=torch.float32
    )

    model = GRUModel()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    loader = DataLoader(
        TensorDataset(X, y),
        batch_size=32,
        shuffle=True
    )

    for epoch in range(EPOCHS):

        model.train()

        for xb, yb in loader:

            optimizer.zero_grad()

            variance = model(xb)

            loss = (
                torch.log(variance)
                + yb / variance
            ).mean()

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()

        if (epoch + 1) % 10 == 0:

            print(
                f"GRU epoch {epoch+1}/{EPOCHS}",
                flush=True
            )

    return model, mean, std


def prevoir(model, mean, std, history, future):

    combined = np.concatenate([history, future])

    X = []

    for i in range(len(history), len(combined)):

        window = combined[i-LOOKBACK:i]

        X.append((window - mean) / std)

    X = torch.tensor(
        np.array(X), dtype=torch.float32
    ).unsqueeze(-1)

    model.eval()

    with torch.no_grad():

        variance = model(X).numpy().astype(float)

    assert np.isfinite(variance).all()
    assert (variance > 0).all()

    return variance


# ==========================================
# 3. Calibration interne au TRAIN
# ==========================================

train = charger(2018, "train")
val = charger(2018, "validation")

assert train["Date"].max() < val["Date"].min()

r_train = train["rendement"].to_numpy(dtype=float)
r_val = val["rendement"].to_numpy(dtype=float)

cut = int(len(r_train) * 0.8)

initial = r_train[:cut]
calibration = r_train[cut:]

assert len(initial) > LOOKBACK
assert len(calibration) > 0

print("\n=== GRU CALIBRATION INTERNE ===")
print("Train initial :", len(initial))
print("Calibration :", len(calibration))
print("Fin calibration :", train["Date"].max())

model, mean, std = entrainer(initial)

variance_cal = prevoir(
    model, mean, std,
    initial, calibration
)

residuals = calibration / np.sqrt(variance_cal)

df_t, loc_t, scale_t = t.fit(residuals)

assert df_t > 1
assert scale_t > 0

z_gru = loc_t + scale_t * t.ppf(0.05, df_t)

# ==========================================
# 4. GRU final de validation
# ==========================================

print("\n=== GRU TRAIN COMPLET ===")

model, mean, std = entrainer(r_train)

variance_val = prevoir(
    model, mean, std,
    r_train, r_val
)

sigma = np.sqrt(variance_val)

gru = pd.DataFrame({
    "Date": val["Date"],
    "modele": "GRU",
    "historique": 2018,
    "rendement_reel": r_val,
    "variance_prevue": variance_val,
    "volatilite_prevue_pct": sigma,
    "VaR_95_pct": -sigma * z_gru
})

# ==========================================
# 5. Alignement et export
# ==========================================

assert len(garch) == len(gru) == 63

assert garch["Date"].equals(gru["Date"])

np.testing.assert_allclose(
    garch["rendement_reel"],
    gru["rendement_reel"]
)

result = pd.concat(
    [garch, gru], ignore_index=True
)

assert np.isfinite(result["VaR_95_pct"]).all()
assert (result["VaR_95_pct"] >= 0).all()

assert not result.duplicated(
    ["Date", "modele"]
).any()

result["exception_95"] = (
    result["rendement_reel"]
    < -result["VaR_95_pct"]
)

result.to_csv(
    REPORTS / "D06_risques_validation.csv",
    index=False
)

pd.DataFrame([{
    "modele": "GRU",
    "df": df_t,
    "loc": loc_t,
    "scale": scale_t,
    "observations_calibration": len(calibration),
    "debut_calibration": train["Date"].iloc[cut],
    "fin_calibration": train["Date"].max()
}]).to_csv(
    REPORTS / "D06_GRU_calibration_validation.csv",
    index=False
)

fit.params.to_csv(
    REPORTS / "D06_GARCH_parametres_validation.csv",
    header=["valeur"]
)

print("\n=== RISQUES VALIDATION D06 ===")

print(
    result.groupby("modele").agg(
        observations=("Date", "count"),
        VaR_moyenne=("VaR_95_pct", "mean"),
        VaR_min=("VaR_95_pct", "min"),
        VaR_max=("VaR_95_pct", "max"),
        exceptions=("exception_95", "sum")
    ).round(4).to_string()
)

print("\n=== PARAMETRES GRU ===")
print("df :", df_t)
print("loc :", loc_t)
print("scale :", scale_t)

print("\nObservations exportees :", len(result))
print("EXPORT OK")
