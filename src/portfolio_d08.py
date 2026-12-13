from pathlib import Path
from datetime import datetime, timezone
import json
import math
import pandas as pd
import pandas_market_calendars as mcal

from pipeline_d08 import run_pipeline
from features_d08 import load_latest_pair

ROOT = Path(__file__).resolve().parents[1]

CONFIG = json.loads(
    (ROOT / "configs/pipeline_d08.json").read_text()
)

OUT = ROOT / CONFIG["output_directory"]
STATE = OUT / "portfolio_state.json"

START = "2026-12-14"
END = "2026-12-18"

FEE = CONFIG["transaction_fee"]
SLIP = CONFIG["slippage"]


def save_state(state):

    temporary = STATE.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(state, indent=4)
    )

    temporary.replace(STATE)


def load_state():

    if STATE.exists():
        return json.loads(STATE.read_text())

    return {
        "cash": float(CONFIG["initial_capital"]),
        "quantity": 0.0,
        "pending": None,
        "history": []
    }


def export_history(state):

    if state["history"]:

        pd.DataFrame(state["history"]).to_csv(
            OUT / "journal_portefeuille.csv",
            index=False
        )


def settle_pending(state, eem):

    pending = state["pending"]

    if pending is None:
        return

    target = pending["date_execution_cible"]

    schedule = mcal.get_calendar("NYSE").schedule(
        start_date=target,
        end_date=target
    )

    if schedule.empty:
        raise ValueError("Seance cible invalide")

    if pd.Timestamp.now(tz="UTC") < schedule.iloc[0]["market_close"]:
        return


    dates = pd.to_datetime(
        eem["Date"]
    ).dt.strftime("%Y-%m-%d")

    rows = eem.loc[dates == target]

    if rows.empty:
        return

    if len(rows) != 1:
        raise ValueError("Seance non unique")

    row = rows.iloc[0]

    opening = float(
        row["Open"] * row["Adj Close"] / row["Close"]
    )

    closing = float(row["Adj Close"])

    assert math.isfinite(opening) and opening > 0
    assert math.isfinite(closing) and closing > 0

    cash = state["cash"]
    qty = state["quantity"]

    action = pending["signal"]

    fee = 0.0
    slippage = 0.0

    if action == "BUY":

        assert qty == 0

        price = opening * (1 + SLIP)

        qty = cash / (price * (1 + FEE))

        amount = qty * price

        fee = amount * FEE
        slippage = qty * (price - opening)

        cash -= amount + fee

    elif action == "SELL":

        assert qty > 0

        price = opening * (1 - SLIP)

        amount = qty * price

        fee = amount * FEE
        slippage = qty * (opening - price)

        cash += amount - fee

        qty = 0.0

    elif action != "HOLD":

        raise ValueError("Signal inconnu")

    equity = cash + qty * closing

    assert cash >= -1e-7
    assert qty >= 0
    assert equity > 0

    state["cash"] = max(cash, 0.0)
    state["quantity"] = qty

    state["history"].append({
        "Date": target,
        "date_signal": pending["date_signal"],
        "run_id": pending["run_id"],
        "timestamp_signal": pending["timestamp_utc"],
        "action": action,
        "open_adj": opening,
        "close_adj": closing,
        "cash": state["cash"],
        "quantity": qty,
        "capital": equity,
        "exposition": qty * closing / equity,
        "frais": fee,
        "slippage": slippage,
        "prediction_MLP_pct": pending["prediction_MLP_pct"],
        "VaR_95_pct": pending["VaR_95_pct"],
        "mode": "paper_trading"
    })

    state["pending"] = None

    save_state(state)
    export_history(state)

    print("SEANCE VALORISEE :", target)
    print("CAPITAL :", round(equity, 2))


def main():

    state = load_state()

    export_history(state)

    # Actualiser les donnees avant valorisation.
    from market_data_d08 import update_market_data

    eem, spy, paths = update_market_data()

    settle_pending(state, eem)

    if state["pending"] is not None:

        print("Signal deja programme, en attente de cloture")
        return

    if len(state["history"]) >= 5:

        print("D08 : CINQ SEANCES TERMINEES")
        return

    result = run_pipeline(
        refresh=False,
        in_position=state["quantity"] > 0
    )

    target = result["date_execution_cible"]

    if not START <= target <= END:

        print("Hors periode prospective :", target)
        return

    timestamp = pd.Timestamp(result["timestamp_utc"])
    opening = pd.Timestamp(result["ouverture_cible_utc"])

    assert timestamp < opening
    assert pd.Timestamp.now(tz="UTC") < opening
    assert result["freshness_verified"]

    assert result["date_signal"] < target

    assert target not in [
        row["Date"] for row in state["history"]
    ]

    state["pending"] = result

    save_state(state)

    print("PROCHAINE SEANCE :", target)
    print("SIGNAL :", result["signal"])
    print("SEANCES TERMINEES :", len(state["history"]))
    print("D08 PORTEFEUILLE : OK")


if __name__ == "__main__":
    main()
