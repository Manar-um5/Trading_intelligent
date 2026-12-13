import streamlit as st
import pandas as pd
import plotly.express as px
import sys

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from backtest_d06 import backtest, config


def show_legacy_paper_trading(reports):

    st.subheader("Simulation de trading virtuel")

    st.warning(
        "Mode demonstration historique D07. "
        "Aucun ordre reel. Les nouvelles seances "
        "seront traitees dans le D08."
    )

    initial = config["initial_capital"]

    predictions = pd.read_csv(
        reports / "D05_predictions_test.csv",
        usecols=[
            "Date",
            "prediction_Ridge",
            "probabilite_hausse_Logistic"
        ],
        parse_dates=["Date"]
    )

    risque = pd.read_csv(
        reports / "D04_previsions_test_final.csv",
        usecols=["Date", "VaR_95_pct"],
        parse_dates=["Date"]
    )

    prix = pd.read_csv(
        ROOT / "data/raw/EEM_20261114_162515.csv",
        parse_dates=["Date"]
    ).sort_values("Date")

    prix["Open_adj"] = (
        prix["Open"] * prix["Adj Close"] / prix["Close"]
    )

    prix["date_signal"] = prix["Date"].shift(1)

    df = predictions.merge(
        risque, on="Date", validate="one_to_one"
    ).merge(
        prix[["Date", "date_signal", "Open_adj", "Adj Close"]],
        on="Date",
        validate="one_to_one"
    ).sort_values("Date").reset_index(drop=True)

    assert len(df) == len(predictions) == len(risque)
    assert (df["date_signal"] < df["Date"]).all()

    if "paper_step" not in st.session_state:
        st.session_state.paper_step = 0

    c1, c2, c3 = st.columns(3)

    if c1.button("Seance suivante", width="stretch"):
        st.session_state.paper_step = min(
            st.session_state.paper_step + 1, len(df)
        )

    if c2.button("Avancer de 5 seances", width="stretch"):
        st.session_state.paper_step = min(
            st.session_state.paper_step + 5, len(df)
        )

    if c3.button("Reinitialiser", width="stretch"):
        st.session_state.paper_step = 0

    n = st.session_state.paper_step

    st.progress(n / len(df))
    st.caption(f"Seances simulees : {n} / {len(df)}")

    if n == 0:

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Capital virtuel", f"${initial:,.2f}")
        c2.metric("Cash", f"${initial:,.2f}")
        c3.metric("Quantite EEM", "0")
        c4.metric("Transactions", "0")

        st.info(
            "Portefeuille initialise. "
            "Cliquez sur Seance suivante pour commencer."
        )

        return

    simulation = df.iloc[:n].copy()

    historique, trades = backtest(simulation)

    dernier = historique.iloc[-1]
    signal = simulation.iloc[-1]

    rendement = (
        dernier["capital"] / initial - 1
    ) * 100

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Capital virtuel",
        f"${dernier['capital']:,.2f}",
        f"{rendement:+.2f}%"
    )

    c2.metric("Cash", f"${dernier['cash']:,.2f}")
    c3.metric("Quantite EEM", f"{dernier['quantite']:.4f}")
    c4.metric("Transactions", len(trades))

    st.markdown("### Derniere seance simulee")

    st.write(
        "Date du signal :",
        signal["date_signal"].strftime("%Y-%m-%d")
    )

    st.write(
        "Date d'execution :",
        signal["Date"].strftime("%Y-%m-%d")
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Rendement prevu",
        f"{signal['prediction_Ridge']:.3f}%"
    )

    c2.metric(
        "Probabilite de hausse",
        f"{signal['probabilite_hausse_Logistic']*100:.2f}%"
    )

    c3.metric(
        "VaR 95%",
        f"{signal['VaR_95_pct']:.2f}%"
    )

    action = dernier["signal"]

    if action == "BUY":
        st.success("Signal BUY : achat fictif execute")

    elif action == "SELL":
        st.warning("Signal SELL : vente fictive executee")

    else:
        st.info("Signal HOLD : aucune transaction")

    tab1, tab2, tab3 = st.tabs([
        "Portefeuille",
        "Journal des ordres",
        "Historique des seances"
    ])

    with tab1:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Exposition",
            f"{dernier['exposition']*100:.2f}%"
        )

        c2.metric(
            "Frais cumules",
            f"${historique['frais'].sum():,.2f}"
        )

        c3.metric(
            "Slippage cumule",
            f"${historique['slippage'].sum():,.2f}"
        )

        fig = px.line(
            historique,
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

        st.plotly_chart(fig, width="stretch")

    with tab2:

        if trades.empty:
            st.info("Aucun ordre fictif pour le moment.")
        else:
            st.dataframe(trades, width="stretch")

        st.download_button(
            "Exporter les ordres fictifs",
            trades.to_csv(index=False),
            file_name="paper_demo_ordres.csv",
            mime="text/csv"
        )

    with tab3:

        journal = historique.merge(
            simulation[[
                "Date", "date_signal",
                "prediction_Ridge",
                "probabilite_hausse_Logistic",
                "VaR_95_pct"
            ]],
            on="Date",
            validate="one_to_one"
        )

        st.dataframe(journal, width="stretch")

        st.download_button(
            "Exporter le journal des seances",
            journal.to_csv(index=False),
            file_name="paper_demo_journal.csv",
            mime="text/csv"
        )

    if n == len(df):
        st.success("Simulation historique terminee.")

    st.caption(
        "Moteur D06 reutilise sans modification. "
        "Prix ajustes et quantites fractionnaires."
    )


def show_paper_trading(reports):

    mode = st.radio(
        "Mode de simulation",
        [
            "Strategie S5 - MLP + GRU",
            "Strategie historique - Ridge + Logistic"
        ],
        key="paper_mode"
    )

    if mode == "Strategie S5 - MLP + GRU":

        from dashboard.paper_hybrid import show_paper_hybrid

        show_paper_hybrid(reports)

    else:

        show_legacy_paper_trading(reports)
