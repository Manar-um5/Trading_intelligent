import streamlit as st
import pandas as pd
import plotly.express as px
import json
from src.strategy_d06 import decision


def show_trading_strategy(reports):

    st.subheader("Stratégie de trading algorithmique")
    st.caption("Ancien protocole : Ridge + Logistic + GARCH | S5 dans le dernier onglet")

    config = json.loads(
        (reports.parent / "configs/strategy_d06.json").read_text()
    )

    periode = st.selectbox(
        "Période",
        ["Test final (2025-2026)", "Validation (2023-2024)"]
    )

    if periode.startswith("Test"):
        suffix = "test_final"
        pred_file = "D05_predictions_test.csv"
        risk_file = "D04_previsions_test_final.csv"
    else:
        suffix = "validation"
        pred_file = "D06_predictions_validation.csv"
        risk_file = "D06_risque_validation.csv"

    pred = pd.read_csv(
        reports / pred_file,
        usecols=["Date", "prediction_Ridge",
                 "probabilite_hausse_Logistic"],
        parse_dates=["Date"]
    )

    risk = pd.read_csv(
        reports / risk_file,
        usecols=["Date", "VaR_95_pct"],
        parse_dates=["Date"]
    )

    bt = pd.read_csv(
        reports / f"D06_backtest_{suffix}.csv",
        parse_dates=["Date"]
    )

    trades = pd.read_csv(
        reports / f"D06_trades_{suffix}.csv",
        parse_dates=["Date", "date_signal"]
    )

    df = pred.merge(
        risk, on="Date", validate="one_to_one"
    ).merge(
        bt, on="Date", validate="one_to_one"
    ).sort_values("Date").reset_index(drop=True)

    assert len(df) == len(pred) == len(risk) == len(bt)

    df["position_avant"] = df["quantite"].shift(1).fillna(0) > 0

    cout = 2 * (
        config["transaction_fee"] + config["slippage"]
    ) * 100

    seuil = max(config["min_expected_return_pct"], cout)

    df["rendement_OK"] = df["prediction_Ridge"] > seuil

    df["probabilite_OK"] = (
        df["probabilite_hausse_Logistic"]
        >= config["min_probability_up"]
    )

    df["risque_OK"] = (
        df["VaR_95_pct"] <= config["max_var95_pct"]
    )

    df["signal_calcule"] = df.apply(
        lambda r: decision(
            r["prediction_Ridge"],
            r["probabilite_hausse_Logistic"],
            r["VaR_95_pct"],
            r["position_avant"]
        ), axis=1
    )

    if not (df["signal"] == df["signal_calcule"]).all():
        st.error("Incohérence des signaux D06")
        st.stop()

    st.success("Signaux conformes au moteur D06")

    def justification(r):
        raisons = []
        if not r["rendement_OK"]:
            raisons.append("Rendement insuffisant")
        if not r["probabilite_OK"]:
            raisons.append("Probabilité insuffisante")
        if not r["risque_OK"]:
            raisons.append("VaR trop élevée")
        return " | ".join(raisons) if raisons else "Conditions satisfaites"

    df["justification"] = df.apply(justification, axis=1)

    df["probabilite_pct"] = (
        df["probabilite_hausse_Logistic"] * 100
    )

    raw = reports.parent / "data/raw/EEM_20261114_162515.csv"

    historique = pd.read_csv(
        raw, usecols=["Date"], parse_dates=["Date"]
    ).sort_values("Date")

    historique["date_signal"] = historique["Date"].shift(1)

    df = df.merge(
        historique, on="Date", how="left",
        validate="one_to_one"
    )

    assert df["date_signal"].notna().all()

    dates = trades[["Date", "date_signal"]].merge(
        df[["Date", "date_signal"]],
        on="Date", suffixes=("_trade", "_historique"),
        validate="one_to_one"
    )

    assert len(dates) == len(trades)
    assert (
        dates["date_signal_trade"] ==
        dates["date_signal_historique"]
    ).all()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Séances", len(df))
    c2.metric("BUY", int((df["signal"] == "BUY").sum()))
    c3.metric("SELL", int((df["signal"] == "SELL").sum()))
    c4.metric("HOLD", int((df["signal"] == "HOLD").sum()))

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "Règles de décision",
        "Signaux de trading",
        "Analyse par séance",
        "Journal des transactions",
        "Stratégies hybrides D06"
    ])

    with tab1:

        st.markdown("### Paramètres figés")

        st.write(f"Rendement attendu > {seuil:.2f}%")
        st.write(f"Probabilité >= {config['min_probability_up']*100:.0f}%")
        st.write(f"VaR 95% <= {config['max_var95_pct']}%")
        st.write(f"Exposition maximale : {config['max_exposure']*100:.0f}%")
        st.write(f"Coût aller-retour : {cout:.2f}%")

        st.success("BUY : conditions satisfaites, aucune position")
        st.warning("SELL : condition non satisfaite, position ouverte")
        st.info("HOLD : maintien en cash ou conservation de la position")

        st.caption("Signal à la clôture t, exécution à l'ouverture t+1.")
        st.caption("Prévisions clôture à clôture utilisées comme approximation.")

    with tab2:

        counts = df["signal"].value_counts().reset_index()
        counts.columns = ["Signal", "Nombre"]

        st.plotly_chart(
            px.bar(
                counts, x="Signal", y="Nombre",
                color="Signal",
                color_discrete_map={
                    "BUY": "#22C55E",
                    "SELL": "#EF4444",
                    "HOLD": "#94A3B8"
                }
            ),
            width="stretch"
        )

        fig = px.line(
            df, x="Date", y="capital",
            title="Capital et signaux de trading"
        )

        for action, color in [
            ("BUY", "green"), ("SELL", "red")
        ]:
            points = df[df["signal"] == action]

            fig.add_scatter(
                x=points["Date"],
                y=points["capital"],
                mode="markers",
                name=action,
                marker=dict(color=color, size=9)
            )

        st.plotly_chart(fig, width="stretch")

        filtre = st.multiselect(
            "Filtrer les signaux",
            ["BUY", "SELL", "HOLD"],
            default=["BUY", "SELL"]
        )

        st.dataframe(
            df[df["signal"].isin(filtre)],
            width="stretch"
        )

    with tab3:

        date = st.selectbox(
            "Date d'exécution",
            df["Date"].dt.strftime("%Y-%m-%d").tolist()
        )

        r = df[df["Date"].dt.strftime("%Y-%m-%d") == date].iloc[0]

        st.write("Date du signal :", r["date_signal"].strftime("%Y-%m-%d"))

        c1, c2, c3 = st.columns(3)

        c1.metric("Rendement prévu", f"{r['prediction_Ridge']:.3f}%")
        c2.metric("Probabilité de hausse", f"{r['probabilite_pct']:.2f}%")
        c3.metric("VaR 95%", f"{r['VaR_95_pct']:.2f}%")

        st.subheader(f"Décision : {r['signal']}")
        st.write("Justification :", r["justification"])

        st.write(
            "Position avant décision :",
            "Ouverte" if r["position_avant"] else "Cash"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Quantité après exécution", f"{r['quantite']:.4f}")
        c2.metric("Cash", f"${r['cash']:,.2f}")
        c3.metric("Exposition", f"{r['exposition']*100:.2f}%")

    with tab4:

        c1, c2, c3 = st.columns(3)

        c1.metric("Ordres", len(trades))
        c2.metric("Frais", f"${trades['frais'].sum():,.2f}")
        c3.metric("Slippage", f"${trades['slippage'].sum():,.2f}")

        st.dataframe(trades, width="stretch")

        st.download_button(
            "Exporter les transactions",
            trades.to_csv(index=False),
            file_name=f"trades_{suffix}.csv",
            mime="text/csv"
        )

    st.download_button(
        "Exporter les signaux",
        df.to_csv(index=False),
        file_name=f"signaux_{suffix}.csv",
        mime="text/csv"
    )


    with tab5:
        from dashboard.advanced_experiments import show_advanced_strategy
        show_advanced_strategy(reports)
        st.divider()
        from dashboard.b08_experiments import show_b08_decisions
        show_b08_decisions(reports)
