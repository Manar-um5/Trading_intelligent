from pathlib import Path
import json

import numpy as np
import pandas as pd

from market_data_d08 import synchronize

ROOT = Path(__file__).resolve().parents[1]

GROUPS = json.loads(
    (ROOT / "configs/feature_groups_d05.json").read_text()
)

FEATURES = [
    feature
    for group in GROUPS.values()
    for feature in group
]


def build_features(eem, spy):

    eem, spy = synchronize(eem, spy)

    df = pd.DataFrame({
        "Date": eem["Date"],
        "prix_EEM": eem["Adj Close"],
        "prix_SPY": spy["Adj Close"]
    })

    for ticker in ["EEM", "SPY"]:

        price = df[f"prix_{ticker}"]

        df[f"rendement_{ticker}"] = (
            np.log(price / price.shift(1)) * 100
        )

        for lag in [1, 2, 3, 5]:

            df[f"{ticker}_lag_{lag}"] = (
                df[f"rendement_{ticker}"].shift(lag)
            )

    for window in [5, 20]:

        df[f"volatilite_{window}j"] = (
            df["rendement_EEM"].rolling(window).std()
        )

        df[f"moyenne_{window}j"] = (
            df["rendement_EEM"].rolling(window).mean()
        )

    df["correlation_EEM_SPY_20j"] = (
        df["rendement_EEM"]
        .rolling(20)
        .corr(df["rendement_SPY"])
    )

    df = df.replace([np.inf, -np.inf], np.nan)

    df = df.dropna(
        subset=FEATURES
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError("Historique insuffisant")

    if not np.isfinite(df[FEATURES].to_numpy()).all():
        raise ValueError("Features invalides")

    if df["Date"].max() != eem["Date"].max():
        raise ValueError("Features recentes indisponibles")

    assert len(FEATURES) == 15
    assert df["Date"].is_monotonic_increasing
    assert not df["Date"].duplicated().any()

    return df


def load_latest_pair():

    folder = ROOT / "data/updates"

    for eem_path in sorted(
        folder.glob("EEM_*.csv"), reverse=True
    ):

        suffix = eem_path.name[4:]
        spy_path = folder / f"SPY_{suffix}"

        if spy_path.exists():

            print("EEM :", eem_path.name)
            print("SPY :", spy_path.name)

            return (
                pd.read_csv(eem_path),
                pd.read_csv(spy_path)
            )

    raise FileNotFoundError(
        "Aucune paire de snapshots synchronises"
    )


if __name__ == "__main__":

    eem, spy = load_latest_pair()

    df = build_features(eem, spy)

    print("Nombre de features :", len(FEATURES))
    print("Nombre de lignes :", len(df))
    print("Derniere date :", df["Date"].max())

    print("\n=== DERNIERES FEATURES ===")
    print(df[["Date"] + FEATURES].tail(1).T)

    print("\nFEATURE ENGINEERING D08 : OK")
