from pathlib import Path
import warnings
import numpy as np
import pandas as pd

from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/experiments"
REPORTS = ROOT / "reports/experiments/D03"

REPORTS.mkdir(parents=True, exist_ok=True)

results = []
predictions = []
failures = []

def evaluate(year, name, val, pred, aic, converged):

    actual = val["cible_rendement"].to_numpy()
    pred = np.asarray(pred)

    assert len(actual) == len(pred)
    assert np.isfinite(pred).all()

    mse = np.mean((actual - pred)**2)

    results.append({
        "modele": name,
        "historique": year,
        "configuration": (
            "SPY_J-1" if name == "SARIMAX"
            else "Sans_features"
        ),
        "observations": len(actual),
        "AIC": aic,
        "convergence": converged,
        "MAE": np.mean(np.abs(actual - pred)),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "Direction_Accuracy": np.mean(
            (actual > 0) == (pred > 0)
        )
    })

    predictions.append(pd.DataFrame({
        "Date": val["date_cible"],
        "modele": name,
        "historique": year,
        "rendement_reel": actual,
        "prediction": pred
    }))

for year in [2018, 2022, 2024]:

    folder = DATA / f"train_{year}"

    train = pd.read_csv(
        folder / "D05_EEM_train.csv"
    ).sort_values("date_cible")

    val = pd.read_csv(
        folder / "D05_EEM_validation.csv"
    ).sort_values("date_cible")

    assert train["date_cible"].max() < \
           val["date_cible"].min()

    assert (train["Date"] < train["date_cible"]).all()
    assert (val["Date"] < val["date_cible"]).all()

    y_train = train["cible_rendement"].to_numpy()
    y_val = val["cible_rendement"].to_numpy()

    print(f"\n=== HISTORIQUE {year} ===")
    print("Train :", len(train))
    print("Validation :", len(val))

    for name in ["ARIMA", "SARIMA", "SARIMAX"]:

        print(f"\nEntrainement {name}...", flush=True)

        try:
            with warnings.catch_warnings(record=True) as caught:

                warnings.simplefilter("always")

                if name == "ARIMA":

                    model = ARIMA(
                        y_train,
                        order=(1, 0, 1)
                    ).fit()

                elif name == "SARIMA":

                    model = SARIMAX(
                        y_train,
                        order=(3, 0, 1),
                        seasonal_order=(1, 0, 0, 5),
                        trend="c",
                        enforce_stationarity=True,
                        enforce_invertibility=True
                    ).fit(disp=False, maxiter=200)

                else:

                    model = SARIMAX(
                        y_train,
                        exog=train[
                            ["rendement_SPY"]
                        ].to_numpy(),
                        order=(3, 0, 1),
                        trend="c",
                        enforce_stationarity=True,
                        enforce_invertibility=True
                    ).fit(disp=False, maxiter=200)

            converged = bool(
                model.mle_retvals.get("converged", False)
            )

            print("Convergence :", converged)

            for warning in caught:
                print("Warning :", warning.message)

            state = model
            pred = []

            for i, actual in enumerate(y_val):

                if name == "SARIMAX":

                    x = np.array([[
                        val.iloc[i]["rendement_SPY"]
                    ]])

                    forecast = state.forecast(
                        steps=1,
                        exog=x
                    )

                    pred.append(float(forecast[0]))

                    state = state.extend(
                        endog=[actual],
                        exog=x
                    )

                else:

                    forecast = state.forecast(steps=1)

                    pred.append(float(forecast[0]))

                    state = state.extend(
                        endog=[actual]
                    )

            evaluate(
                year, name, val, pred,
                model.aic, converged
            )

            print(
                f"{name} | "
                f"RMSE={results[-1]['RMSE']:.6f} | "
                f"MAE={results[-1]['MAE']:.6f}"
            )

        except Exception as error:

            failures.append({
                "historique": year,
                "modele": name,
                "erreur": str(error)
            })

            print("ERREUR :", error)

pd.DataFrame(
    failures,
    columns=["historique", "modele", "erreur"]
).to_csv(
    REPORTS / "D03_erreurs_modeles.csv",
    index=False
)

if not results:
    raise RuntimeError("Aucun modele entraine avec succes")

results_df = pd.DataFrame(results).sort_values("RMSE")

results_df.to_csv(
    REPORTS / "D03_comparaison_modeles_classiques.csv",
    index=False
)

pd.concat(
    predictions,
    ignore_index=True
).to_csv(
    REPORTS / "D03_predictions_modeles_classiques.csv",
    index=False
)

print("\n=== CLASSEMENT MODELES CLASSIQUES ===")
print(results_df.to_string(index=False))

# Ajouter les resultats Prophet
prophet = pd.read_csv(
    REPORTS / "D03_comparaison_prophet.csv"
)

# Ajouter les baselines deja evaluees
ridge = pd.read_csv(
    ROOT / "reports/experiments/D05/D05_feature_selection.csv"
)

baselines = ridge[
    ridge["configuration"].isin([
        "F0_Zero", "F0_Moyenne"
    ])
].copy()

baselines["modele"] = "Baseline"

# Exclure les modeles non converges du classement eligible
eligible = results_df[
    results_df["convergence"] == True
]

columns = [
    "modele",
    "historique",
    "configuration",
    "observations",
    "MAE",
    "RMSE",
    "Direction_Accuracy"
]

global_results = pd.concat([
    eligible[columns],
    prophet[columns],
    baselines[columns]
], ignore_index=True).sort_values("RMSE")

global_results.to_csv(
    REPORTS / "D03_comparaison_globale.csv",
    index=False
)

print("\n=== CLASSEMENT GLOBAL D03 ===")
print(global_results.to_string(index=False))

print("\nExperiences classiques reussies :", len(results))
print("Experiences en erreur :", len(failures))
print("\nComparaison D03 terminee.")
