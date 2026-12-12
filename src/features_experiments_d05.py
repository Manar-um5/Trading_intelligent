from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/processed"
OUTPUT = DATA / "experiments"

with open(ROOT / "configs/split_config.json") as f:
    config = json.load(f)

eem = pd.read_csv(
    DATA / "EEM_rendements.csv",
    parse_dates=["Date"]
)

spy = pd.read_csv(
    DATA / "SPY_rendements.csv",
    parse_dates=["Date"]
)

df = eem[["Date", "rendement"]].merge(
    spy[["Date", "rendement"]],
    on="Date",
    suffixes=("_EEM", "_SPY"),
    validate="one_to_one"
)

df = df.sort_values("Date").reset_index(drop=True)

assert len(df) == len(eem) == len(spy)
assert df["Date"].is_unique

# Date de la prochaine seance
df["date_cible"] = df["Date"].shift(-1)

# Cible : rendement EEM du lendemain
df["cible_rendement"] = df["rendement_EEM"].shift(-1)

df["cible_direction"] = (
    df["cible_rendement"] > 0
).astype(int)

# Groupes de variables explicatives
feature_groups = {
    "eem": ["rendement_EEM"],
    "spy": ["rendement_SPY"],
    "volatilite": [],
    "moyennes": [],
    "correlation": []
}

for lag in [1, 2, 3, 5]:

    eem_col = f"EEM_lag_{lag}"
    spy_col = f"SPY_lag_{lag}"

    df[eem_col] = df["rendement_EEM"].shift(lag)
    df[spy_col] = df["rendement_SPY"].shift(lag)

    feature_groups["eem"].append(eem_col)
    feature_groups["spy"].append(spy_col)

for window in [5, 20]:

    vol_col = f"volatilite_{window}j"
    mean_col = f"moyenne_{window}j"

    df[vol_col] = (
        df["rendement_EEM"].rolling(window).std()
    )

    df[mean_col] = (
        df["rendement_EEM"].rolling(window).mean()
    )

    feature_groups["volatilite"].append(vol_col)
    feature_groups["moyennes"].append(mean_col)

df["correlation_EEM_SPY_20j"] = (
    df["rendement_EEM"]
    .rolling(20)
    .corr(df["rendement_SPY"])
)

feature_groups["correlation"].append(
    "correlation_EEM_SPY_20j"
)

features = [
    col
    for group in feature_groups.values()
    for col in group
]

df = df.replace([np.inf, -np.inf], np.nan)

df = df.dropna(
    subset=features + [
        "cible_rendement",
        "date_cible"
    ]
).reset_index(drop=True)

assert (df["Date"] < df["date_cible"]).all()

validation_start = pd.Timestamp(
    config["validation_start"]
)

test_start = pd.Timestamp(
    config["test_start"]
)

summary = []

for start in config["train_start_candidates"]:

    year = pd.Timestamp(start).year

    folder = OUTPUT / f"train_{year}"
    folder.mkdir(parents=True, exist_ok=True)

    train = df[
        (df["Date"] >= pd.Timestamp(start))
        & (df["date_cible"] < validation_start)
    ].copy()

    validation = df[
        (df["date_cible"] >= validation_start)
        & (df["date_cible"] < test_start)
    ].copy()

    test = df[
        df["date_cible"] >= test_start
    ].copy()

    assert train["date_cible"].max() < \
           validation["date_cible"].min()

    assert validation["date_cible"].max() < \
           test["date_cible"].min()

    for name, part in [
        ("train", train),
        ("validation", validation),
        ("test", test)
    ]:

        part.to_csv(
            folder / f"D05_EEM_{name}.csv",
            index=False
        )

        summary.append({
            "historique": year,
            "split": name,
            "observations": len(part),
            "features": len(features),
            "debut_cible": part["date_cible"].min(),
            "fin_cible": part["date_cible"].max()
        })

with open(
    ROOT / "configs/feature_groups_d05.json", "w"
) as f:
    json.dump(feature_groups, f, indent=4)

reports = ROOT / "reports/experiments/D05"
reports.mkdir(parents=True, exist_ok=True)

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    reports / "D05_features_summary.csv",
    index=False
)

print("\n=== D05 : FEATURE ENGINEERING ===")
print(summary_df.to_string(index=False))

print("\n=== GROUPES DE FEATURES ===")

for group, cols in feature_groups.items():
    print(group, ":", cols)

print("\nNombre total de features :", len(features))
print("Feature engineering termine.")
