import json
import pandas as pd
from pathlib import Path

with open("configs/split_config.json") as f:
    config = json.load(f)

source = Path("data/processed")
output = source / "experiments"
output.mkdir(parents=True, exist_ok=True)

summary = []

for ticker in ["EEM", "SPY"]:

    df = pd.read_csv(
        source / f"{ticker}_rendements.csv",
        parse_dates=["Date"]
    ).sort_values("Date")

    for start in config["train_start_candidates"]:

        year = start[:4]
        folder = output / f"train_{year}"
        folder.mkdir(parents=True, exist_ok=True)

        train = df[
            (df["Date"] >= start) &
            (df["Date"] < config["validation_start"])
        ]

        validation = df[
            (df["Date"] >= config["validation_start"]) &
            (df["Date"] < config["test_start"])
        ]

        test = df[
            df["Date"] >= config["test_start"]
        ]

        assert train["Date"].max() < validation["Date"].min()
        assert validation["Date"].max() < test["Date"].min()

        for name, subset in [
            ("train", train),
            ("validation", validation),
            ("test", test)
        ]:
            subset.to_csv(
                folder / f"{ticker}_{name}.csv",
                index=False
            )

            summary.append({
                "ticker": ticker,
                "experience": year,
                "ensemble": name,
                "observations": len(subset),
                "debut": subset["Date"].min().date(),
                "fin": subset["Date"].max().date()
            })

result = pd.DataFrame(summary)

result.to_csv(
    "reports/D03_split_experiments.csv",
    index=False
)

print(result.to_string(index=False))
print("\nDecoupage termine avec succes.")
