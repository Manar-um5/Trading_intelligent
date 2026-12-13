from pathlib import Path

import streamlit as st
import pandas as pd
import plotly.express as px


def show_paper_hybrid(reports):

    st.subheader("Paper Trading — Strategie S5")

    st.warning(
        "Rejeu historique du test D06. "
        "Aucun ordre reel ni prediction en direct."
    )

    base = Path(reports) / "experiments/D06"

    selection = pd.read_csv(
        base / "D06_strategies_selectionnees.csv"
    )

    s5 = selection[
        selection["strategie"].str.startswith("S5")
    ]

    assert len(s5) == 1

    params = s5.iloc[0]
    strategy = params["strategie"]

    history = pd.read_csv(
        base / "D06_backtest_hybride_test.csv",
        parse_dates=["Date", "date_signal"]
    )

    history = history[
        history["strategie"] == strategy
    ].sort_values("Date")

    predictions = pd.read_csv(
        base / "D06_consolidation_test.csv",
        parse_dates=["Date"]
    )

    df = history.merge(
        predictions,
        on="Date",
        validate="one_to_one"
    ).sort_values("Date").reset_index(drop=True)

    assert len(df) == len(history) == 64
    assert (df["date_signal"] < df["Date"]).all()

    initial = 100000

    st.caption(
        f"{strategy} | MLP + GRU | "
        f"Rendement > {params['seuil_rendement']} % | "
        f"VaR <= {params['seuil_VaR']} %"
    )

    key = "paper_hybrid_step"

    if key not in st.session_state:
        st.session_state[key] = 0

    c1, c2, c3 = st.columns(3)

    if c1.button(
        "Seance suivante",
        key="hybrid_next"
    ):
        st.session_state[key] = min(
            st.session_state[key] + 1, len(df)
        )

    if c2.button(
        "Avancer de 5 seances",
        key="hybrid_next5"
    ):
        st.session_state[key] = min(
            st.session_state[key] + 5, len(df)
        )

    if c3.button(
        "Reinitialiser",
        key="hybrid_reset"
    ):
        st.session_state[key] = 0

    n = st.session_state[key]

    st.progress(n / len(df))
    st.caption(f"Seances simulees : {n}/{len(df)}")

    if n == 0:

        st.metric(
            "Capital virtuel",
            f"${initial:,.2f}"
        )

        st.info(
            "Portefeuille initialise. "
            "Avancez pour commencer la simulation."
        )

        return

    visible = df.iloc[:n].copy()
    last = visible.iloc[-1]

    trades = visible[
        visible["action"].isin(["BUY", "SELL"])
    ]

    rendement = (
        last["capital"] / initial - 1
    ) * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Capital virtuel",
        f"${last['capital']:,.2f}",
        f"{rendement:+.2f}%"
    )

    c2.metric(
        "Exposition",
        f"{last['exposition']*100:.2f}%"
    )

    c3.metric("Transactions", len(trades))

    c4.metric(
        "Couts cumules",
        f"${visible['frais'].sum() + visible['slippage'].sum():,.2f}"
    )

    st.markdown("### Derniere seance simulee")

    st.write(
        "Date du signal :",
        last["date_signal"].strftime("%Y-%m-%d")
    )

    st.write(
        "Date d'execution :",
        last["Date"].strftime("%Y-%m-%d")
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Prediction MLP",
        f"{last['prediction_MLP']:.3f}%"
    )

    c2.metric(
        "VaR 95% GRU",
        f"{last['VaR_GRU']:.3f}%"
    )

    c3.metric("Action", last["action"])

    if last["action"] == "BUY":
        st.success("Achat fictif execute.")

    elif last["action"] == "SELL":
        st.warning("Vente fictive executee.")

    else:
        st.info("HOLD : aucune transaction.")

    tab1, tab2, tab3 = st.tabs([
        "Portefeuille",
        "Journal des ordres",
        "Historique"
    ])

    with tab1:

        fig = px.line(
            visible,
            x="Date",
            y="capital",
            markers=True,
            title="Evolution du capital virtuel"
        )

        fig.add_hline(
            y=initial,
            line_dash="dash",
            annotation_text="Capital initial"
        )

        st.plotly_chart(
            fig,
            width="stretch"
        )

    with tab2:

        orders = trades[[
            "Date",
            "date_signal",
            "action",
            "frais",
            "slippage"
        ]]

        st.dataframe(
            orders,
            width="stretch"
        )

        st.download_button(
            "Exporter les ordres S5",
            orders.to_csv(index=False),
            file_name="paper_S5_ordres.csv",
            key="paper_S5_orders_export"
        )

    with tab3:

        st.dataframe(
            visible,
            width="stretch"
        )

        st.download_button(
            "Exporter le journal S5",
            visible.to_csv(index=False),
            file_name="paper_S5_journal.csv",
            key="paper_S5_history_export"
        )

    if n == len(df):
        st.success("Simulation historique terminee.")

    st.caption(
        "Rejeu progressif des resultats D06. "
        "Les previsions et les transactions "
        "ont ete calculees auparavant."
    )
