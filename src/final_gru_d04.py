from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/experiments/train_2018"
REPORTS = ROOT / "reports/experiments/D04"
REPORTS.mkdir(parents=True, exist_ok=True)

LOOKBACK = 20
EPOCHS = 50
HIDDEN_SIZE = 32
SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)

train = pd.read_csv(DATA / "EEM_train.csv")
val = pd.read_csv(DATA / "EEM_validation.csv")
test = pd.read_csv(DATA / "EEM_test.csv")

history = pd.concat([train, val], ignore_index=True)

r_hist = history["rendement"].to_numpy(dtype=float)
r_test = test["rendement"].to_numpy(dtype=float)

assert np.isfinite(r_hist).all()
assert np.isfinite(r_test).all()

assert pd.to_datetime(history["Date"]).max() < \
       pd.to_datetime(test["Date"]).min()

mean = r_hist.mean()
std = max(r_hist.std(), 1e-8)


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


def make_sequences(returns, start):

    X, y = [], []

    for i in range(start, len(returns)):
        window = returns[i - LOOKBACK:i]
        X.append((window - mean) / std)
        y.append(returns[i] ** 2)

    return (
        torch.tensor(
            np.array(X), dtype=torch.float32
        ).unsqueeze(-1),
        torch.tensor(
            np.array(y), dtype=torch.float32
        )
    )


X_train, y_train = make_sequences(
    r_hist, LOOKBACK
)

model = GRUModel()

optimizer = torch.optim.Adam(
    model.parameters(), lr=0.001
)

loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=32,
    shuffle=True
)

print("Train + Validation :", len(r_hist))
print("Test :", len(r_test))

for epoch in range(EPOCHS):

    model.train()
    total_loss = 0.0

    for X_batch, y_batch in loader:

        optimizer.zero_grad()

        variance = model(X_batch)

        loss = (
            torch.log(variance)
            + y_batch / variance
        ).mean()

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0
        )

        optimizer.step()

        total_loss += loss.item() * len(X_batch)

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1}/{EPOCHS} "
            f"| Loss: {total_loss / len(X_train):.6f}"
        )

model.eval()

# Previsions sur le test, a un jour
combined = np.concatenate([r_hist, r_test])

X_test, _ = make_sequences(
    combined, len(r_hist)
)

with torch.no_grad():
    predicted = model(X_test).numpy().astype(float)

assert np.isfinite(predicted).all()
assert (predicted > 0).all()

realized = r_test ** 2

qlike = np.mean(
    np.log(predicted) + realized / predicted
)

mse = np.mean((predicted - realized) ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(predicted - realized))

result = pd.DataFrame({
    "Date": test["Date"],
    "modele": "GRU",
    "historique": 2018,
    "rendement": r_test,
    "variance_realisee": realized,
    "variance_prevue": predicted,
    "volatilite_prevue_pct": np.sqrt(predicted)
})

result.to_csv(
    REPORTS / "D04_GRU_test_final.csv",
    index=False
)

# Calibration des residus hors entrainement initial
validation = pd.read_csv(
    REPORTS / "D04_previsions_deep_learning.csv"
)

calibration = validation[
    (validation["modele"] == "GRU")
    & (validation["historique"].astype(str) == "2018")
].copy()

calibration = calibration.merge(
    val[["Date", "rendement"]],
    on="Date",
    validate="one_to_one"
)

calibration["residu_standardise"] = (
    calibration["rendement"]
    / np.sqrt(calibration["variance_prevue"])
)

calibration.to_csv(
    REPORTS / "D04_GRU_calibration.csv",
    index=False
)

metrics = pd.DataFrame([{
    "modele": "GRU",
    "historique": 2018,
    "observations": len(r_test),
    "QLIKE": qlike,
    "MSE_variance": mse,
    "RMSE_variance": rmse,
    "MAE_variance": mae
}])

metrics.to_csv(
    REPORTS / "D04_GRU_metriques_test.csv",
    index=False
)

torch.save({
    "model_state_dict": model.state_dict(),
    "model_type": "GRU",
    "mean": float(mean),
    "std": float(std),
    "lookback": LOOKBACK,
    "hidden_size": HIDDEN_SIZE
}, REPORTS / "GRU_2018_final.pt")

print("\n=== D04 : GRU TEST FINAL ===")
print(metrics.to_string(index=False))
print("\nFichiers enregistres.")
