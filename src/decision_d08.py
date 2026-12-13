from pathlib import Path
import json
import math

ROOT = Path(__file__).resolve().parents[1]

CONFIG = json.loads(
    (ROOT / "configs/pipeline_d08.json").read_text()
)


def generate_signal(prediction, in_position=False):

    if not isinstance(in_position, bool):
        raise ValueError("Position invalide")

    expected_return = float(
        prediction["prediction_MLP_pct"]
    )

    var95 = float(prediction["VaR_95_pct"])

    if not math.isfinite(expected_return):
        raise ValueError("Rendement invalide")

    if not math.isfinite(var95) or var95 < 0:
        raise ValueError("VaR invalide")

    min_return = CONFIG["min_expected_return_pct"]
    max_var = CONFIG["max_var95_pct"]

    return_ok = expected_return > min_return
    risk_ok = var95 <= max_var

    eligible = return_ok and risk_ok

    reasons = []

    if not return_ok:
        reasons.append(
            "Rendement prevu insuffisant"
        )

    if not risk_ok:
        reasons.append(
            "VaR superieure au seuil autorise"
        )

    if eligible:

        action = "HOLD" if in_position else "BUY"

        reasons.append(
            "Conditions de rendement et risque satisfaites"
        )

    else:

        action = "SELL" if in_position else "HOLD"

    return {
        **prediction,
        "strategy": CONFIG["strategy"],
        "position_ouverte": in_position,
        "condition_rendement": return_ok,
        "condition_risque": risk_ok,
        "eligible": eligible,
        "signal": action,
        "exposition_cible": 1.0 if eligible else 0.0,
        "seuil_rendement_pct": min_return,
        "seuil_VaR_95_pct": max_var,
        "reasons": reasons,
        "execution": "prochaine_ouverture",
        "mode": "paper_trading"
    }


if __name__ == "__main__":

    from features_d08 import (
        load_latest_pair,
        build_features
    )

    from prediction_d08 import generate_prediction

    eem, spy = load_latest_pair()

    features = build_features(eem, spy)

    prediction = generate_prediction(features)

    for position in [False, True]:

        result = generate_signal(
            prediction,
            in_position=position
        )

        print(json.dumps(result, indent=4))

    print("MOTEUR DE DECISION S5 : OK")
