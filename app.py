import streamlit as st
from pathlib import Path
import pandas as pd
import plotly.express as px

ROOT = Path(__file__).resolve().parent
REPORTS = ROOT / "reports"
DATA = ROOT / "data" / "raw"

st.set_page_config(
    page_title="B08 - EEM QuantLab",
    page_icon="📈",
    layout="wide"
)

st.sidebar.title("📈 QUANT LAB")
st.sidebar.markdown("### B08 — EEM")
st.sidebar.caption("Trading Intelligent | Master IDLD")

page = st.sidebar.radio(
    "Navigation",
    [
        "01 - Market Data",
        "02 - Model Laboratory",
        "03 - Risk Management",
        "04 - Trading Strategy",
        "05 - Backtesting",
        "06 - Paper Trading",
        "07 - Model Training"
    ]
)

st.sidebar.divider()
st.sidebar.info("Simulation académique - Aucun argent réel")

st.sidebar.caption("Capital initial : 100 000 USD")
st.sidebar.caption("Actif principal : EEM")
st.sidebar.caption("Benchmark de marché : SPY")

st.title(page)

if page == "01 - Market Data":
    st.subheader("Exploration des données de marché")

    ticker = st.selectbox("Sélectionner un actif", ["EEM", "SPY"])

    files = sorted(DATA.glob(f"{ticker}_*.csv"))

    if not files:
        st.error("Fichier de données introuvable.")
        st.stop()

    df = pd.read_csv(files[-1], parse_dates=["Date"])
    df = df.sort_values("Date")
    df["Rendement_pct"] = df["Adj Close"].pct_change() * 100

    st.caption(f"Snapshot : {files[-1].name}")

    periode = st.date_input(
        "Période d'analyse",
        value=(df["Date"].min().date(), df["Date"].max().date()),
        min_value=df["Date"].min().date(),
        max_value=df["Date"].max().date()
    )

    if len(periode) != 2:
        st.stop()

    selected = df[
        (df["Date"].dt.date >= periode[0]) &
        (df["Date"].dt.date <= periode[1])
    ]

    if selected.empty:
        st.warning("Aucune séance sur cette période.")
        st.stop()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Actif", ticker)
    c2.metric("Séances", len(selected))
    c3.metric("Dernier prix ajusté", f"${selected['Adj Close'].iloc[-1]:.2f}")
    c4.metric("Valeurs manquantes (source)", int(selected[df.columns[:-1]].isna().sum().sum()))

    st.plotly_chart(
        px.line(selected, x="Date", y="Adj Close",
                title=f"{ticker} - Evolution du prix ajusté",
                labels={"Adj Close": "Prix ajusté (USD)"}),
        width="stretch"
    )

    st.plotly_chart(
        px.bar(selected, x="Date", y="Volume",
               title=f"{ticker} - Volume journalier"),
        width="stretch"
    )

    st.plotly_chart(
        px.line(selected, x="Date", y="Rendement_pct",
                title=f"{ticker} - Rendements journaliers (%)"),
        width="stretch"
    )

    st.subheader("Qualité des données")

    c1, c2 = st.columns(2)
    c1.metric("Dates dupliquées", int(selected["Date"].duplicated().sum()))
    c2.metric("Rendements extrêmes (> 10 %)",
              int((selected["Rendement_pct"].abs() > 10).sum()))

    st.dataframe(selected, width="stretch")

    st.download_button(
        "Exporter les données CSV",
        selected.to_csv(index=False),
        file_name=f"{ticker}_market_data.csv",
        mime="text/csv"
    )

    st.divider()
    from dashboard.market_update import show_market_update
    show_market_update(ROOT, ticker)

elif page == "02 - Model Laboratory":
    from dashboard.model_lab import show_model_lab
    show_model_lab(REPORTS)

elif page == "03 - Risk Management":
    from dashboard.risk_management import show_risk_management
    show_risk_management(REPORTS)

elif page == "04 - Trading Strategy":
    from dashboard.trading_strategy import show_trading_strategy
    show_trading_strategy(REPORTS)

elif page == "05 - Backtesting":
    from dashboard.backtesting import show_backtesting
    show_backtesting(REPORTS)

elif page == "06 - Paper Trading":
    from dashboard.paper_trading import show_paper_trading
    show_paper_trading(REPORTS)

elif page == "07 - Model Training":
    from dashboard.model_training import show_model_training
    show_model_training(REPORTS)

else:
    st.info("Module en cours de développement.")
