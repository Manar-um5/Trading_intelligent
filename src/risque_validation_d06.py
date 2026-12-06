from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import t
from arch import arch_model

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

train = pd.read_csv(DATA / "EEM_train.csv")

val = pd.read_csv(
    REPORTS / "D04_previsions_validation.csv"
)

modele = arch_model(
    train["rendement"],
    mean="Constant",
    vol="GARCH",
    p=1,
    q=1,
    dist="t"
)

fit = modele.fit(disp="off")

mu = float(fit.params["mu"])
nu = float(fit.params["nu"])

z = t.ppf(0.05, nu) * np.sqrt((nu - 2) / nu)

val["VaR_95_pct"] = -(
    mu + val["volatilite_GARCH"] * z
)

val = val.rename(columns={
    "volatilite_GARCH": "volatilite_prevue_pct"
})

resultats = val[[
    "Date",
    "volatilite_prevue_pct",
    "VaR_95_pct"
]]

resultats.to_csv(
    REPORTS / "D06_risque_validation.csv",
    index=False
)

print("=== D06 : RISQUE VALIDATION ===")
print("Observations :", len(resultats))
print(resultats.head().to_string(index=False))
print("Export OK")
