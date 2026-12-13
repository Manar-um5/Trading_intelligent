
import pandas as pd
import streamlit as st
import plotly.express as px


def show_b08_features(reports):
    st.subheader("Sélection des variables — B08")

    df = pd.read_csv(
        reports / "experiments/D05/D05_feature_selection.csv"
    )

    st.dataframe(df, width="stretch")

    st.plotly_chart(
        px.bar(
            df, x="configuration", y="RMSE",
            color="historique", barmode="group",
            title="Contribution des variables sur validation"
        ),
        width="stretch"
    )

    st.info(
        "EEM + SPY améliore légèrement le RMSE "
        "de validation. Aucun modèle final de "
        "régression ne dépasse la baseline zéro sur le test."
    )


def show_b08_risk(reports):
    st.subheader("Asymétrie des chocs — B08")

    base = reports / "experiments/D04"

    metrics = pd.read_csv(
        base / "D04_B08_comparaison_volatilite.csv"
    )

    risk = pd.read_csv(
        base / "D04_B08_previsions_GARCH_GJR.csv",
        parse_dates=["Date"]
    )

    coverage = pd.read_csv(
        base / "D04_B08_backtesting_VaR_ES.csv"
    )

    params = pd.read_csv(
        base / "D04_B08_parametres_finaux.csv"
    )

    st.caption(
        "Historique commun depuis 2022. "
        "Test : août à octobre 2026, 64 séances."
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Gamma GJR-GARCH", "0.102352")
    c2.metric("P-value robuste", "0.003627")
    c3.metric("Gain QLIKE", "0.32 %")

    st.dataframe(params, width="stretch")

    st.plotly_chart(
        px.bar(
            metrics, x="modele", y="QLIKE",
            color="modele",
            title="GARCH symétrique vs GJR-GARCH"
        ),
        width="stretch"
    )

    st.dataframe(metrics, width="stretch")

    st.plotly_chart(
        px.line(
            risk, x="Date",
            y="volatilite_prevue_pct",
            color="modele",
            title="Volatilité conditionnelle prévue (%)"
        ),
        width="stretch"
    )

    level = st.radio(
        "Niveau de confiance B08",
        [95, 99],
        horizontal=True,
        key="b08_risk_level"
    )

    st.plotly_chart(
        px.line(
            risk, x="Date",
            y=f"VaR_{level}_pct",
            color="modele",
            title=f"Comparaison VaR {level} %"
        ),
        width="stretch"
    )

    st.markdown("### Couverture de la VaR et ES")
    st.dataframe(coverage, width="stretch")

    st.warning(
        "Asymétrie statistiquement significative, "
        "mais aucune amélioration de la couverture "
        "VaR observée. Résultats exploratoires."
    )


def show_b08_decisions(reports):
    st.subheader("Impact de l'asymétrie sur les décisions")

    df = pd.read_csv(
        reports / "experiments/D06/"
        "D06_B08_comparaison_signaux.csv",
        parse_dates=["Date", "date_signal"]
    )

    st.info(
        "MLP identique, rendement prévu > 0.20 %, "
        "VaR 95 % <= 2.50 %. "
        "Seul le modèle de risque change."
    )

    c1, c2 = st.columns(2)

    c1.metric(
        "Positions différentes",
        int(df["difference_position_GARCH_GJR"].sum())
    )

    c2.metric(
        "Actions différentes",
        int(df["difference_action_GARCH_GJR"].sum())
    )

    fig = px.line(
        df, x="Date",
        y=["VaR_GARCH", "VaR_GJR", "VaR_GRU"],
        title="Comparaison des filtres de risque"
    )

    fig.add_hline(
        y=2.5, line_dash="dash",
        annotation_text="Seuil S5 : 2.50 %"
    )

    st.plotly_chart(fig, width="stretch")

    st.markdown("### Séances avec décisions différentes")

    st.dataframe(
        df[
            df["difference_action_GARCH_GJR"] == True
        ],
        width="stretch"
    )

    st.caption(
        "La stratégie S5-GRU reste celle sélectionnée "
        "sur validation pour le paper trading."
    )


def show_b08_backtesting(reports):
    st.subheader("Backtesting comparatif — Asymétrie B08")

    base = reports / "experiments/D06"

    metrics = pd.read_csv(
        base / "D06_B08_comparaison_strategies.csv"
    )

    history = pd.read_csv(
        base / "D06_B08_backtest.csv",
        parse_dates=["Date"]
    ).sort_values("Date")

    st.caption(
        "Capital initial : 100 000 USD. "
        "Seuils identiques, sans réoptimisation."
    )

    cols = st.columns(3)

    for col, (_, row) in zip(cols, metrics.iterrows()):
        col.metric(
            row["strategie"],
            f"{row['rendement_net_pct']:+.2f} %",
            f"{row['capital_final']:,.2f} USD"
        )

    st.dataframe(metrics, width="stretch")

    st.plotly_chart(
        px.line(
            history, x="Date", y="capital",
            color="strategie",
            title="Évolution comparative du capital"
        ),
        width="stretch"
    )

    history["peak"] = history.groupby(
        "strategie"
    )["capital"].cummax().clip(lower=100000)

    history["drawdown"] = (
        history["capital"] / history["peak"] - 1
    ) * 100

    st.plotly_chart(
        px.line(
            history, x="Date", y="drawdown",
            color="strategie",
            title="Drawdown comparatif (%)"
        ),
        width="stretch"
    )

    metric = st.selectbox(
        "Indicateur à comparer",
        ["rendement_net_pct", "Sharpe",
         "max_drawdown_pct", "exposition_pct",
         "transactions", "couts"],
        key="b08_bt_metric"
    )

    st.plotly_chart(
        px.bar(
            metrics, x="strategie", y=metric,
            color="strategie",
            title=metric
        ),
        width="stretch"
    )

    st.warning(
        "Comparaison exploratoire sur 64 séances. "
        "Aucune supériorité statistique démontrée."
    )
