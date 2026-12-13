from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4

import argparse
import json
import logging
import pandas as pd

from market_data_d08 import update_market_data

from features_d08 import (
    build_features,
    load_latest_pair
)

from prediction_d08 import generate_prediction
from decision_d08 import generate_signal
from calendar_d08 import verify_freshness

ROOT = Path(__file__).resolve().parents[1]

CONFIG = json.loads(
    (ROOT / "configs/pipeline_d08.json").read_text()
)

OUTPUT = ROOT / CONFIG["output_directory"]
OUTPUT.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[
        logging.FileHandler(OUTPUT / "pipeline.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger("D08")


def run_pipeline(refresh=False, in_position=False):

    started = datetime.now(timezone.utc)

    run_id = (
        started.strftime("%Y%m%d_%H%M%S")
        + "_" + uuid4().hex[:8]
    )

    logger.info("DEMARRAGE PIPELINE %s", run_id)

    try:

        if refresh:

            eem, spy, paths = update_market_data()

        else:

            eem, spy = load_latest_pair()

        logger.info("Collecte et synchronisation OK")

        features = build_features(eem, spy)

        logger.info(
            "Features disponibles : %s lignes",
            len(features)
        )

        freshness = verify_freshness(
            features['Date'].iloc[-1]
        )

        logger.info('Controle de fraicheur OK')

        prediction = generate_prediction(features)

        logger.info("Inference MLP et GRU OK")

        signal = generate_signal(
            prediction,
            in_position=in_position
        )

        result = {
            "run_id": run_id,
            "timestamp_utc": started.isoformat(),
            "status": "SUCCESS",
            "data_source": (
                "refresh" if refresh else "snapshot"
            ),
            "observations": len(features),
            "auto_retrain": False,
            "ordre_execute": False,
            **freshness,
            **signal
        }

        for previous_path in sorted(OUTPUT.glob("signal_*.json")):

            previous = json.loads(
                previous_path.read_text()
            )

            same_signal = all(
                previous.get(key) == result.get(key)
                for key in [
                    "asset",
                    "date_signal",
                    "date_execution_cible",
                    "strategy",
                    "position_ouverte"
                ]
            )

            if (
                same_signal
                and previous.get("freshness_verified")
                and previous.get("status") == "SUCCESS"
            ):

                logger.info(
                    "DOUBLON EVITE : %s",
                    previous["run_id"]
                )

                return {
                    **previous,
                    "status": "ALREADY_PROCESSED"
                }

        path = OUTPUT / f"signal_{run_id}.json"

        path.write_text(
            json.dumps(result, indent=4),
            encoding="utf-8"
        )

        journal = OUTPUT / "journal_signaux.csv"

        row = pd.DataFrame([{
            "run_id": run_id,
            "timestamp_utc": result["timestamp_utc"],
            "date_signal": result["date_signal"],
            "strategy": result["strategy"],
            "prediction_MLP_pct": result["prediction_MLP_pct"],
            "volatilite_GRU_pct": result["volatilite_GRU_pct"],
            "VaR_95_pct": result["VaR_95_pct"],
            "VaR_99_pct": result["VaR_99_pct"],
            "position_ouverte": in_position,
            "signal": result["signal"],
            "exposition_cible": result["exposition_cible"],
            "mode": "paper_trading",
            "ordre_execute": False
        }])

        row.to_csv(
            journal,
            mode="a",
            header=not journal.exists(),
            index=False
        )

        logger.info(
            "Signal genere : %s",
            result["signal"]
        )

        logger.info("Rapport sauvegarde : %s", path)

        logger.info("PIPELINE D08 : SUCCESS")

        return result

    except Exception:

        logger.exception("ECHEC PIPELINE D08")
        raise


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--refresh",
        action="store_true"
    )

    parser.add_argument(
        "--in-position",
        action="store_true"
    )

    args = parser.parse_args()

    result = run_pipeline(
        refresh=args.refresh,
        in_position=args.in_position
    )

    print(json.dumps(result, indent=4))
