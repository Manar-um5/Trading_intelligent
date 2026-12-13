from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import json

import numpy as np
import pandas as pd
import yfinance as yf

yf.config.debug.hide_exceptions = False

ROOT = Path(__file__).resolve().parents[1]

CONFIG = json.loads(
    (ROOT / "configs/pipeline_d08.json").read_text()
)

REQUIRED = [
    "Date", "Open", "High", "Low",
    "Close", "Adj Close", "Volume"
]


def validate_data(df):

    df = df.copy()

    if not set(REQUIRED).issubset(df.columns):
        raise ValueError("Colonnes manquantes")

    df = df[REQUIRED]

    df["Date"] = pd.to_datetime(
        df["Date"].astype(str).str[:10],
        errors="raise"
    )

    df = df.sort_values("Date").reset_index(drop=True)

    if df.empty:
        raise ValueError("Dataset vide")

    if df["Date"].duplicated().any():
        raise ValueError("Dates dupliquees")

    if df["Date"].isna().any():
        raise ValueError("Dates manquantes")

    numeric = REQUIRED[1:]

    df[numeric] = df[numeric].apply(
        pd.to_numeric, errors="raise"
    )

    if not np.isfinite(df[numeric].to_numpy()).all():
        raise ValueError("Valeurs invalides")

    if (df[REQUIRED[1:6]] <= 0).any().any():
        raise ValueError("Prix invalides")

    if (df["Volume"] < 0).any():
        raise ValueError("Volume invalide")

    return df


def download_asset(ticker):

    df = yf.Ticker(ticker).history(
        start=CONFIG["data_start"],
        end=datetime.now(timezone.utc).date().isoformat(),
        auto_adjust=False,
        timeout=30
    )

    return validate_data(df.reset_index())


def synchronize(eem, spy):

    eem = validate_data(eem)
    spy = validate_data(spy)

    if not eem["Date"].equals(spy["Date"]):
        raise ValueError("Calendriers non synchronises")

    return eem, spy


def update_market_data():

    eem = download_asset(CONFIG["asset"])
    spy = download_asset(CONFIG["benchmark"])

    eem, spy = synchronize(eem, spy)

    output = ROOT / CONFIG["snapshot_directory"]
    output.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )

    run_id = f"{stamp}_{uuid4().hex[:8]}"

    paths = {}

    for ticker, df in [
        (CONFIG["asset"], eem),
        (CONFIG["benchmark"], spy)
    ]:

        path = output / f"{ticker}_{run_id}.csv"

        df.to_csv(path, index=False)

        paths[ticker] = path

        print(
            ticker,
            "| Seances :", len(df),
            "| Derniere date :", df["Date"].max().date()
        )

    print("SYNCHRONISATION : OK")

    return eem, spy, paths


if __name__ == "__main__":
    update_market_data()
