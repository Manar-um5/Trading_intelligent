from pathlib import Path
import numpy as np
import pandas as pd
from arch import arch_model

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/experiments"
REPORTS = ROOT / "reports/experiments/D04"
REPORTS.mkdir(parents=True, exist_ok=True)

EXPERIENCES = ["2018", "2022", "2024"]

MODELS = {
    "ARCH": {"p": 1, "o": 0, "q": 0},
    "GARCH": {"p": 1, "o": 0, "q": 1},
    "GJR-GARCH": {"p": 1, "o": 1, "q": 1}
}

results = []
predictions = []

for year in EXPERIENCES:

    folder = DATA / f"train_{year}"

    train = pd.read_csv(folder / "EEM_train.csv")
    val = pd.read_csv(folder / "EEM_validation.csv")

    r_train = train["rendement"].astype(float)
    r_val = val["rendement"].astype(float)

    realized = r_val.to_numpy() ** 2

    for name, spec in MODELS.items():

        print(f"\nEntrainement : {name} | {year}")

        model = arch_model(
            r_train,
            mean="Constant",
            vol="GARCH",
            dist="t",
            **spec
        )

        fit = model.fit(disp="off")

        if fit.convergence_flag != 0:
            print("Attention : convergence non atteinte")
            continue

        params = fit.params

        mu = params["mu"]
        omega = params["omega"]
        alpha = params["alpha[1]"]
        beta = params.get("beta[1]", 0.0)
        gamma = params.get("gamma[1]", 0.0)

        last_variance = float(
            fit.conditional_volatility.iloc[-1] ** 2
        )

        last_residual = float(r_train.iloc[-1] - mu)

        forecasts = []

        for actual_return in r_val:

            variance = (
                omega
                + alpha * last_residual ** 2
                + gamma * (last_residual < 0)
                * last_residual ** 2
                + beta * last_variance
            )

            variance = max(variance, 1e-8)

            forecasts.append(variance)

            last_variance = variance
            last_residual = actual_return - mu

        predicted = np.array(forecasts)

        qlike = np.mean(
            np.log(predicted) + realized / predicted
        )

        mse = np.mean((predicted - realized) ** 2)
        rmse = np.sqrt(mse)
        mae = np.mean(np.abs(predicted - realized))

        results.append({
            "historique": year,
            "modele": name,
            "train_size": len(train),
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
                "modele": name,
                "variance_realisee": actual,
                "variance_prevue": forecast,
                "volatilite_prevue": np.sqrt(forecast)
            })

comparison = pd.DataFrame(results).sort_values("QLIKE")

comparison.to_csv(
    REPORTS / "D04_comparaison_econometrique.csv",
    index=False
)

pd.DataFrame(predictions).to_csv(
    REPORTS / "D04_previsions_econometriques.csv",
    index=False
)

print("\n=== COMPARAISON DES MODELES ===")
print(comparison.to_string(index=False))

print("\nExperiences terminees.")
