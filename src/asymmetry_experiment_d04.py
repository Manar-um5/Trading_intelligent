from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, chi2, binomtest
from scipy.special import xlogy
from arch import arch_model

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/experiments/train_2022"
REPORTS = ROOT / "reports/experiments/D04"
REPORTS.mkdir(parents=True, exist_ok=True)

train = pd.read_csv(DATA / "EEM_train.csv")
val = pd.read_csv(DATA / "EEM_validation.csv")
test = pd.read_csv(DATA / "EEM_test.csv")

for df in [train, val, test]:
    df["Date"] = pd.to_datetime(df["Date"])
    assert df["Date"].is_monotonic_increasing
    assert not df["Date"].duplicated().any()
    assert np.isfinite(df["rendement"]).all()

assert train["Date"].max() < val["Date"].min()
assert val["Date"].max() < test["Date"].min()

history = pd.concat([train, val], ignore_index=True)

r_hist = history["rendement"].astype(float)
r_test = test["rendement"].to_numpy(dtype=float)

assert len(test) == 64

print("\n=== PROTOCOLE B08 ===")
print("Historique :", history["Date"].min())
print("Fin estimation :", history["Date"].max())
print("Debut test :", test["Date"].min())
print("Fin test :", test["Date"].max())
print("Observations test :", len(test))

all_predictions = []
all_parameters = []
metrics = []
risk_results = []


def log_likelihood(p, x, n):
    return float(
        xlogy(x, p) + xlogy(n - x, 1 - p)
    )


def transition_likelihood(n0, n1):
    total = n0 + n1
    if total == 0:
        return 0.0
    return log_likelihood(n1 / total, n1, total)


for name, asymmetry in [
    ("GARCH", 0),
    ("GJR-GARCH", 1)
]:

    model = arch_model(
        r_hist,
        mean="Constant",
        vol="GARCH",
        p=1,
        o=asymmetry,
        q=1,
        dist="t"
    )

    fit = model.fit(disp="off")

    if fit.convergence_flag != 0:
        raise RuntimeError(
            f"{name}: convergence non atteinte"
        )

    mu = float(fit.params["mu"])
    omega = float(fit.params["omega"])
    alpha = float(fit.params["alpha[1]"])
    beta = float(fit.params["beta[1]"])
    gamma = float(fit.params.get("gamma[1]", 0))
    nu = float(fit.params["nu"])

    assert nu > 2

    persistence = alpha + beta + gamma / 2

    all_parameters.append({
        "modele": name,
        "mu": mu,
        "omega": omega,
        "alpha": alpha,
        "beta": beta,
        "gamma": gamma,
        "gamma_pvalue": fit.pvalues.get(
            "gamma[1]", np.nan
        ),
        "nu": nu,
        "persistance": persistence,
        "AIC": fit.aic,
        "BIC": fit.bic
    })

    h = float(
        fit.conditional_volatility.iloc[-1] ** 2
    )

    last_residual = float(r_hist.iloc[-1] - mu)

    forecasts = []

    for actual in r_test:

        shock = last_residual ** 2

        negative_shock = int(last_residual < 0)

        h = (
            omega
            + alpha * shock
            + gamma * shock * negative_shock
            + beta * h
        )

        if not np.isfinite(h) or h <= 0:
            raise ValueError(
                f"{name}: variance invalide"
            )

        forecasts.append(h)

        # Actualisation uniquement apres prediction
        last_residual = actual - mu

    predicted = np.array(forecasts)
    realized = r_test ** 2
    sigma = np.sqrt(predicted)

    df = pd.DataFrame({
        "Date": test["Date"],
        "modele": name,
        "historique": 2022,
        "rendement": r_test,
        "variance_realisee": realized,
        "variance_prevue": predicted,
        "volatilite_prevue_pct": sigma
    })

    mse = np.mean((predicted - realized) ** 2)

    metrics.append({
        "modele": name,
        "observations": len(test),
        "QLIKE": np.mean(
            np.log(predicted) + realized / predicted
        ),
        "MSE_variance": mse,
        "RMSE_variance": np.sqrt(mse),
        "MAE_variance": np.mean(
            np.abs(predicted - realized)
        )
    })

    for level in [95, 99]:

        p = 1 - level / 100

        q = t.ppf(p, nu)
        factor = np.sqrt((nu - 2) / nu)

        z = factor * q

        es_z = (
            -factor * t.pdf(q, nu)
            * (nu + q ** 2)
            / ((nu - 1) * p)
        )

        var = -(mu + sigma * z)
        es = -(mu + sigma * es_z)

        assert np.isfinite(var).all()
        assert np.isfinite(es).all()
        assert np.all(es >= var - 1e-8)

        hits = (r_test < -var).astype(int)

        df[f"VaR_{level}_pct"] = var
        df[f"ES_{level}_pct"] = es
        df[f"exception_{level}"] = hits.astype(bool)

        n = len(hits)
        x = int(hits.sum())
        phat = x / n

        lr_uc = max(
            0.0,
            -2 * (
                log_likelihood(p, x, n)
                - log_likelihood(phat, x, n)
            )
        )

        n00 = n01 = n10 = n11 = 0

        for previous, current in zip(
            hits[:-1], hits[1:]
        ):
            if previous == 0 and current == 0:
                n00 += 1
            elif previous == 0 and current == 1:
                n01 += 1
            elif previous == 1 and current == 0:
                n10 += 1
            else:
                n11 += 1

        ll0 = transition_likelihood(
            n00 + n10, n01 + n11
        )

        ll1 = (
            transition_likelihood(n00, n01)
            + transition_likelihood(n10, n11)
        )

        lr_ind = max(0.0, 2 * (ll1 - ll0))

        valid_ind = (
            n00 + n01 > 0
            and n10 + n11 > 0
        )

        mask = hits.astype(bool)

        mean_loss = (
            (-r_test[mask]).mean()
            if x else np.nan
        )

        mean_es = (
            es[mask].mean()
            if x else np.nan
        )

        risk_results.append({
            "modele": name,
            "niveau": level,
            "observations": n,
            "exceptions": x,
            "exceptions_attendues": n * p,
            "taux_observe": phat,
            "taux_attendu": p,
            "VaR_moyenne_pct": var.mean(),
            "ES_moyen_pct": es.mean(),
            "Kupiec_pvalue": chi2.sf(lr_uc, 1),
            "Binomial_exact_pvalue": binomtest(
                x, n, p
            ).pvalue,
            "Christoffersen_pvalue": (
                chi2.sf(lr_ind, 1)
                if valid_ind else np.nan
            ),
            "Couverture_conditionnelle_pvalue": (
                chi2.sf(lr_uc + lr_ind, 2)
                if valid_ind else np.nan
            ),
            "perte_moyenne_exceptions_pct": mean_loss,
            "ES_moyen_exceptions_pct": mean_es,
            "ecart_perte_ES_pct": mean_loss - mean_es
        })

    all_predictions.append(df)


predictions = pd.concat(
    all_predictions, ignore_index=True
)

metrics_df = pd.DataFrame(metrics).sort_values("QLIKE")
risk_df = pd.DataFrame(risk_results)
params_df = pd.DataFrame(all_parameters)

# Verification de reproductibilite du GARCH existant
reference = pd.read_csv(
    REPORTS / "D04_previsions_risques_final.csv"
)

reference = reference[
    reference["modele"] == "GARCH"
].reset_index(drop=True)

current = predictions[
    predictions["modele"] == "GARCH"
].reset_index(drop=True)

assert pd.to_datetime(reference["Date"]).tolist() == \
       pd.to_datetime(current["Date"]).tolist()

for column in [
    "rendement",
    "variance_prevue",
    "VaR_95_pct",
    "ES_95_pct",
    "VaR_99_pct",
    "ES_99_pct"
]:
    np.testing.assert_allclose(
        reference[column],
        current[column],
        rtol=1e-6,
        atol=1e-8
    )

print("\nGARCH de reference reproduit avec succes.")

predictions.to_csv(
    REPORTS / "D04_B08_previsions_GARCH_GJR.csv",
    index=False
)

metrics_df.to_csv(
    REPORTS / "D04_B08_comparaison_volatilite.csv",
    index=False
)

risk_df.to_csv(
    REPORTS / "D04_B08_backtesting_VaR_ES.csv",
    index=False
)

params_df.to_csv(
    REPORTS / "D04_B08_parametres_finaux.csv",
    index=False
)

print("\n=== PARAMETRES ===")
print(params_df.to_string(index=False))

print("\n=== COMPARAISON VOLATILITE ===")
print(metrics_df.to_string(index=False))

print("\n=== BACKTESTING VAR ET ES ===")
print(risk_df.to_string(index=False))

print("\nExperimentation B08 terminee.")
