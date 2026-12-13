import pandas as pd
import pandas_market_calendars as mcal


def verify_freshness(date_signal, now=None):

    now = (
        pd.Timestamp.now(tz="UTC")
        if now is None
        else pd.Timestamp(now)
    )

    if now.tzinfo is None:
        raise ValueError("Timestamp sans fuseau horaire")

    now = now.tz_convert("UTC")

    calendar = mcal.get_calendar("NYSE")

    schedule = calendar.schedule(
        start_date=(now - pd.Timedelta(days=30)).date(),
        end_date=(now + pd.Timedelta(days=30)).date()
    )

    closed = schedule[
        schedule["market_close"] <= now
    ]

    if closed.empty:
        raise ValueError("Aucune seance cloturee")

    expected = closed.index[-1].date()

    actual = pd.Timestamp(date_signal).date()

    if actual != expected:

        raise ValueError(
            f"Donnees non conformes : "
            f"date recue={actual}, "
            f"date attendue={expected}"
        )

    future = schedule[
        schedule.index.date > expected
    ]

    if future.empty:
        raise ValueError("Prochaine seance indisponible")

    next_session = future.iloc[0]

    if next_session["market_open"] <= now:
        raise ValueError(
            "Ouverture cible deja passee"
        )

    return {
        "freshness_verified": True,
        "derniere_seance_cloturee": str(expected),
        "date_execution_cible": str(
            future.index[0].date()
        ),
        "ouverture_cible_utc": (
            next_session["market_open"].isoformat()
        )
    }


if __name__ == "__main__":

    import json

    result = verify_freshness("2026-12-11")

    print(json.dumps(result, indent=4))

    print("CONTROLE DE FRAICHEUR : OK")
