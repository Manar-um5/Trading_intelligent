from pathlib import Path
import random
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/experiments"
REPORTS = ROOT / "reports/experiments/D04"
REPORTS.mkdir(parents=True, exist_ok=True)

LOOKBACK = 20
EPOCHS = 50
BATCH_SIZE = 32
HIDDEN_SIZE = 32
LEARNING_RATE = 0.001
SEED = 42

torch.set_num_threads(2)

def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


class VolatilityModel(nn.Module):

    def __init__(self, model_type):
        super().__init__()

        recurrent = (
            nn.LSTM if model_type == "LSTM"
            else nn.GRU
        )

        self.rnn = recurrent(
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
        return self.output(out[:, -1, :]).squeeze(-1) + 1e-6


def make_sequences(returns, mean, std, start):

    X, y = [], []

    for i in range(start, len(returns)):

        window = returns[i - LOOKBACK:i]

        X.append((window - mean) / std)
        y.append(returns[i] ** 2)

    X = torch.tensor(
        np.array(X), dtype=torch.float32
    ).unsqueeze(-1)

    y = torch.tensor(
        np.array(y), dtype=torch.float32
    )

    return X, y


results = []
predictions = []

for year in ["2018", "2022", "2024"]:

    folder = DATA / f"train_{year}"

    train = pd.read_csv(folder / "EEM_train.csv")
    val = pd.read_csv(folder / "EEM_validation.csv")

    r_train = train["rendement"].to_numpy(dtype=float)
    r_val = val["rendement"].to_numpy(dtype=float)

    assert np.isfinite(r_train).all()
    assert np.isfinite(r_val).all()

    # Normalisation uniquement sur le train
    mean = r_train.mean()
    std = max(r_train.std(), 1e-8)

    X_train, y_train = make_sequences(
        r_train, mean, std, LOOKBACK
    )

    # Historique connu progressivement
    combined = np.concatenate([r_train, r_val])

    X_val, y_val = make_sequences(
        combined, mean, std, len(r_train)
    )

    for model_type in ["LSTM", "GRU"]:

        set_seed()

        print(f"\n=== {model_type} | {year} ===")

        model = VolatilityModel(model_type)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE
        )

        loader = DataLoader(
            TensorDataset(X_train, y_train),
            batch_size=BATCH_SIZE,
            shuffle=True
        )

        # Entrainement uniquement sur le train
        for epoch in range(EPOCHS):

            model.train()
            total_loss = 0.0

            for X_batch, y_batch in loader:

                optimizer.zero_grad()

                variance = model(X_batch)

                # QLIKE loss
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
                    f"| Loss: "
                    f"{total_loss / len(X_train):.6f}"
                )

        # Evaluation sur validation
        model.eval()

        with torch.no_grad():
            predicted = model(X_val).numpy().astype(float)

        realized = r_val ** 2

        assert np.isfinite(predicted).all()
        assert (predicted > 0).all()
        assert len(predicted) == len(realized)

        qlike = np.mean(
            np.log(predicted) + realized / predicted
        )

        mse = np.mean((predicted - realized) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(predicted - realized))

        results.append({
            "historique": year,
            "modele": model_type,
            "train_size": len(train),
            "train_sequences": len(X_train),
            "validation_size": len(val),
            "QLIKE": qlike,
            "MSE_variance": mse,
            "RMSE_variance": rmse,
            "MAE_variance": mae
        })

        for date, actual, forecast in zip(
            val["Date"], realized, predicted
        ):

            predictions.append({
                "Date": date,
                "historique": year,
                "modele": model_type,
                "variance_realisee": actual,
                "variance_prevue": forecast,
                "volatilite_prevue": np.sqrt(forecast)
            })

        torch.save({
            "model_state_dict": model.state_dict(),
            "model_type": model_type,
            "mean": float(mean),
            "std": float(std),
            "lookback": LOOKBACK,
            "hidden_size": HIDDEN_SIZE
        }, REPORTS / f"{model_type}_{year}.pt")

        print(f"QLIKE validation : {qlike:.6f}")


comparison = pd.DataFrame(results).sort_values("QLIKE")

comparison.to_csv(
    REPORTS / "D04_comparaison_deep_learning.csv",
    index=False
)

pd.DataFrame(predictions).to_csv(
    REPORTS / "D04_previsions_deep_learning.csv",
    index=False
)

# Comparaison globale des 15 experiences
econometric = pd.read_csv(
    REPORTS / "D04_comparaison_econometrique.csv"
)

global_comparison = pd.concat(
    [econometric, comparison],
    ignore_index=True
).sort_values("QLIKE")

global_comparison.to_csv(
    REPORTS / "D04_comparaison_globale.csv",
    index=False
)

print("\n=== RESULTATS DEEP LEARNING ===")
print(comparison.to_string(index=False))

print("\n=== COMPARAISON GLOBALE ===")
print(global_comparison.to_string(index=False))

print("\nExperiences D04 terminees.")
