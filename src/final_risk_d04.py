from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t, chi2
from scipy.special import xlogy
from arch import arch_model

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed/experiments/train_2022"
REPORTS = ROOT / "reports/experiments/D04"

train = pd.read_csv(DATA / "EEM_train.csv")
val = pd.read_csv(DATA / "EEM_validation.csv")
test = pd.read_csv(DATA / "EEM_test.csv")

history = pd.concat([train, val], ignore_index=True)

r_hist = history["rendement"].astype(float)
r_test = test["rendement"].to_numpy(dtype=float)

assert pd.to_datetime(history["Date"]).max() < \
       pd.to_datetime(test["Date"]).min()

# ==========================================
# 1. GARCH FINAL
# ==========================================

model = arch_model(
    r_hist,
    mean="Constant",
    vol="GARCH",
    p=1,
    q=1,
    dist="t"
)

fit = model.fit(disp="off")

if fit.convergence_flag != 0:
    raise RuntimeError("GARCH : convergence non atteinte")

mu = float(fit.params["mu"])
omega = float(fit.params["omega"])
alpha = float(fit.params["alpha[1]"])
beta = float(fit.params["beta[1]"])
nu = float(fit.params["nu"])

h = float(fit.conditional_volatility.iloc[-1] ** 2)
last_residual = float(r_hist.iloc[-1] - mu)

forecasts = []

for actual in r_test:

    h = omega + alpha * last_residual**2 + beta * h
    h = max(h, 1e-8)

    forecasts.append(h)

    last_residual = actual - mu

garch = pd.DataFrame({
    "Date": test["Date"],
    "modele": "GARCH",
    "historique": 2022,
    "rendement": r_test,
    "variance_realisee": r_test**2,
    "variance_prevue": forecasts,
    "volatilite_prevue_pct": np.sqrt(forecasts)
})

fit.params.to_csv(
    REPORTS / "D04_GARCH_parametres_finaux.csv",
    header=["valeur"]
)

# ==========================================
# 2. CHARGER GRU
# ==========================================

gru = pd.read_csv(
    REPORTS / "D04_GRU_test_final.csv"
)

assert gru["Date"].tolist() == garch["Date"].tolist()
assert np.allclose(gru["rendement"], r_test)

calibration = pd.read_csv(
    REPORTS / "D04_GRU_calibration.csv"
)

residuals = calibration[
    "residu_standardise"
].to_numpy(dtype=float)

assert np.isfinite(residuals).all()

# Student-t ajustee sur les residus de validation
gru_df, gru_loc, gru_scale = t.fit(residuals)

if gru_df <= 1:
    raise ValueError(
        "ES Student-t non fini pour GRU"
    )

pd.DataFrame([{
    "df": gru_df,
    "loc": gru_loc,
    "scale": gru_scale,
    "observations": len(residuals)
}]).to_csv(
    REPORTS / "D04_GRU_calibration_parametres.csv",
    index=False
)

# ==========================================
# 3. VAR ET EXPECTED SHORTFALL
# ==========================================

def add_risk(df, model_name):

    df = df.copy()

    sigma = df["volatilite_prevue_pct"].to_numpy()
    returns = df["rendement"].to_numpy()

    for level in [95, 99]:

        p = 1 - level / 100

        if model_name == "GARCH":

            q = t.ppf(p, nu)
            factor = np.sqrt((nu - 2) / nu)

            z = factor * q

            es_z = (
                -factor * t.pdf(q, nu)
                * (nu + q**2)
                / ((nu - 1) * p)
            )

            var = -(mu + sigma * z)
            es = -(mu + sigma * es_z)

        else:

            q = t.ppf(p, gru_df)

            z = gru_loc + gru_scale * q

            es_z = gru_loc - (
                gru_scale * t.pdf(q, gru_df)
                * (gru_df + q**2)
                / ((gru_df - 1) * p)
            )

            var = -sigma * z
            es = -sigma * es_z

        assert np.isfinite(var).all()
        assert np.isfinite(es).all()
        assert np.all(es >= var - 1e-8)

        df[f"VaR_{level}_pct"] = var
        df[f"ES_{level}_pct"] = es
        df[f"exception_{level}"] = returns < -var

    return df


gru = add_risk(gru, "GRU")
garch = add_risk(garch, "GARCH")

# ==========================================
# 4. METRIQUES DE VOLATILITE
# ==========================================

metrics = []

for df in [gru, garch]:

    actual = df["variance_realisee"].to_numpy()
    predicted = df["variance_prevue"].to_numpy()

    mse = np.mean((predicted - actual)**2)

    metrics.append({
        "modele": df["modele"].iloc[0],
        "historique": df["historique"].iloc[0],
        "observations": len(df),
        "QLIKE": np.mean(
            np.log(predicted) + actual / predicted
        ),
        "MSE_variance": mse,
        "RMSE_variance": np.sqrt(mse),
        "MAE_variance": np.mean(
            np.abs(predicted - actual)
        )
    })

# ==========================================
# 5. BACKTESTING DES RISQUES
# ==========================================

def log_likelihood(p, x, n):

    return float(
        xlogy(x, p) + xlogy(n-x, 1-p)
    )


def transition_likelihood(n0, n1):

    total = n0 + n1

    if total == 0:
        return 0.0

    return log_likelihood(n1 / total, n1, total)


risk_results = []

for df in [gru, garch]:

    for level in [95, 99]:

        hits = df[f"exception_{level}"].astype(int).to_numpy()

        n = len(hits)
        x = int(hits.sum())

        p0 = 1 - level / 100
        phat = x / n

        lr_uc = max(0.0, -2 * (
            log_likelihood(p0, x, n)
            - log_likelihood(phat, x, n)
        ))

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

        log_l0 = transition_likelihood(
            n00 + n10, n01 + n11
        )

        log_l1 = (
            transition_likelihood(n00, n01)
            + transition_likelihood(n10, n11)
        )

        lr_ind = max(0.0, 2 * (log_l1 - log_l0))

        independence_valid = (
            (n00 + n01 > 0)
            and (n10 + n11 > 0)
        )

        lr_cc = lr_uc + lr_ind

        mask = hits.astype(bool)

        losses = -df["rendement"].to_numpy()
        es = df[f"ES_{level}_pct"].to_numpy()

        mean_loss = (
            losses[mask].mean() if x else np.nan
        )

        mean_es = (
            es[mask].mean() if x else np.nan
        )

        risk_results.append({
            "modele": df["modele"].iloc[0],
            "niveau": level,
            "observations": n,
            "exceptions": x,
            "exceptions_attendues": n * p0,
            "taux_observe": phat,
            "taux_attendu": p0,
            "VaR_moyenne_pct": df[
                f"VaR_{level}_pct"
            ].mean(),
            "ES_moyen_pct": es.mean(),
            "Kupiec_pvalue": chi2.sf(lr_uc, 1),
            "Christoffersen_pvalue": (
                chi2.sf(lr_ind, 1)
                if independence_valid else np.nan
            ),
            "Couverture_conditionnelle_pvalue": (
                chi2.sf(lr_cc, 2)
                if independence_valid else np.nan
            ),
            "perte_moyenne_exceptions_pct": mean_loss,
            "ES_moyen_exceptions_pct": mean_es,
            "ecart_perte_ES_pct": mean_loss - mean_es
        })

# ==========================================
# 6. EXPORT FINAL
# ==========================================

metrics_df = pd.DataFrame(metrics).sort_values("QLIKE")
risk_df = pd.DataFrame(risk_results)

metrics_df.to_csv(
    REPORTS / "D04_comparaison_test_final.csv",
    index=False
)

risk_df.to_csv(
    REPORTS / "D04_backtesting_risques_final.csv",
    index=False
)

pd.concat(
    [gru, garch], ignore_index=True
).to_csv(
    REPORTS / "D04_previsions_risques_final.csv",
    index=False
)

print("\n=== COMPARAISON FINALE GRU / GARCH ===")
print(metrics_df.to_string(index=False))

print("\n=== BACKTESTING FINAL VAR / ES ===")
print(risk_df.to_string(index=False))

print("\nCalculs finaux D04 termines.")
