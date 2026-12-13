from pathlib import Path

import pandas as pd
import streamlit as st
import plotly.express as px


def load_report(reports, folder, filename):

    path = Path(reports) / "experiments" / folder / filename

    return pd.read_csv(path)


def show_advanced_risk(reports):

    st.subheader("Volatilité et risque — D04")

    st.caption(
        "Comparaison des modèles économétriques "
        "et Deep Learning."
    )

    split = st.radio(
        "Échantillon",
        ["Validation", "Test"],
        horizontal=True,
        key="advanced_risk_split"
    )

    filename = (
        "D04_comparaison_globale.csv"
        if split == "Validation"
        else "D04_comparaison_test_final.csv"
    )

    df = load_report(reports, "D04", filename)

    metric = st.selectbox(
        "Métrique de volatilité",
        [
            "QLIKE",
            "RMSE_variance",
            "MAE_variance",
            "MSE_variance"
        ],
        key="advanced_risk_metric"
    )

    df["Configuration"] = (
        df["modele"].astype(str)
        + " | "
        + df["historique"].astype(str)
    )

    st.plotly_chart(
        px.bar(
            df.sort_values(metric),
            x="Configuration",
            y=metric,
            color="modele",
            title=f"Comparaison — {split}"
        ),
        width="stretch"
    )

    st.dataframe(
        df.sort_values(metric),
        width="stretch"
    )

    st.info(
        "GRU retenu selon le QLIKE de validation. "
        "GARCH dépasse GRU en QLIKE sur le test initial."
    )

    st.divider()

    st.markdown("### Prévisions de volatilité")

    risk = load_report(
        reports,
        "D04",
        "D04_previsions_risques_final.csv"
    )

    risk["Date"] = pd.to_datetime(risk["Date"])

    st.plotly_chart(
        px.line(
            risk,
            x="Date",
            y="volatilite_prevue_pct",
            color="modele",
            title="Volatilité prévue — test final (%)"
        ),
        width="stretch"
    )

    level = st.selectbox(
        "Niveau de confiance",
        [95, 99],
        key="advanced_risk_level"
    )

    model = st.selectbox(
        "Modèle de risque",
        sorted(risk["modele"].unique()),
        key="advanced_risk_model"
    )

    selected = risk[risk["modele"] == model].copy()

    selected["Seuil_VaR"] = -selected[
        f"VaR_{level}_pct"
    ]

    selected["Seuil_ES"] = -selected[
        f"ES_{level}_pct"
    ]

    st.plotly_chart(
        px.line(
            selected,
            x="Date",
            y=[
                "rendement",
                "Seuil_VaR",
                "Seuil_ES"
            ],
            title=f"{model} — VaR et ES {level} %"
        ),
        width="stretch"
    )

    st.metric(
        "Exceptions VaR",
        int(selected[f"exception_{level}"].sum())
    )

    st.markdown("### Tests statistiques de couverture")

    coverage = load_report(
        reports,
        "D04",
        "D04_backtesting_risques_final.csv"
    )

    st.dataframe(
        coverage,
        width="stretch"
    )

    st.warning(
        "Le test contient seulement 64 séances. "
        "La puissance statistique est limitée."
    )


def show_advanced_strategy(reports):

    st.subheader("Stratégies intelligentes — D06")

    selected = load_report(
        reports,
        "D06",
        "D06_strategies_selectionnees.csv"
    )

    eligible = selected[
        selected["selection"] == "validation"
    ]

    best = eligible.sort_values(
        "Sharpe",
        ascending=False
    ).iloc[0]

    st.success(
        f"Stratégie retenue sur validation : "
        f"{best['strategie']}"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Sharpe validation",
        f"{best['Sharpe']:.4f}"
    )

    c2.metric(
        "Seuil rendement",
        f"{best['seuil_rendement']:.2f} %"
    )

    c3.metric(
        "VaR maximale",
        f"{best['seuil_VaR']:.2f} %"
    )

    st.markdown("""
    **Architecture retenue :**

    MLP régression + GRU risque

    - Prévision du rendement à t+1.
    - Contrôle de la VaR à 95 %.
    - Aucun filtre de classification.
    - Exécution à l'ouverture suivante.
    - Sans levier ni vente à découvert.
    """)

    st.markdown("### Seuils sélectionnés")

    st.dataframe(
        selected,
        width="stretch"
    )

    grid = load_report(
        reports,
        "D06",
        "D06_optimisation_hybride.csv"
    )

    st.metric(
        "Configurations évaluées",
        len(grid)
    )

    strategy = st.selectbox(
        "Stratégie à analyser",
        sorted(grid["strategie"].unique()),
        key="advanced_strategy_name"
    )

    subset = grid[
        grid["strategie"] == strategy
    ].copy()

    st.plotly_chart(
        px.scatter(
            subset,
            x="max_drawdown_pct",
            y="rendement_net_pct",
            color="Sharpe",
            size="transactions",
            hover_data=[
                "seuil_proba",
                "seuil_rendement",
                "seuil_VaR"
            ],
            title="Compromis rendement-risque"
        ),
        width="stretch"
    )

    st.dataframe(
        subset.sort_values(
            "Sharpe",
            ascending=False
        ),
        width="stretch"
    )

    st.download_button(
        "Exporter les configurations",
        grid.to_csv(index=False),
        file_name="optimisation_D06.csv",
        mime="text/csv",
        key="advanced_strategy_export"
    )

    st.warning(
        "Seuils optimisés uniquement sur validation. "
        "S0 est inactive et la robustesse des autres "
        "stratégies reste à confirmer."
    )


def show_advanced_backtesting(reports):

    st.subheader("Backtesting hybride — D06")

    split = st.radio(
        "Période",
        ["validation", "test"],
        index=1,
        horizontal=True,
        key="advanced_bt_split"
    )

    summary = load_report(
        reports,
        "D06",
        f"D06_comparaison_hybride_{split}.csv"
    )

    history = load_report(
        reports,
        "D06",
        f"D06_backtest_hybride_{split}.csv"
    )

    trades = load_report(
        reports,
        "D06",
        f"D06_trades_hybride_{split}.csv"
    )

    history["Date"] = pd.to_datetime(history["Date"])

    selected = load_report(
        reports,
        "D06",
        "D06_strategies_selectionnees.csv"
    )

    best = selected[
        selected["selection"] == "validation"
    ].sort_values(
        "Sharpe",
        ascending=False
    ).iloc[0]["strategie"]

    row = summary[
        summary["strategie"] == best
    ].iloc[0]

    st.caption(
        f"Stratégie sélectionnée sur validation : {best}"
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Capital final",
        f"${row['capital_final']:,.2f}"
    )

    c2.metric(
        "Rendement net",
        f"{row['rendement_net_pct']:.2f} %"
    )

    c3.metric(
        "Sharpe",
        f"{row['Sharpe']:.4f}"
    )

    c4.metric(
        "Drawdown maximal",
        f"{row['max_drawdown_pct']:.2f} %"
    )

    st.dataframe(
        summary,
        width="stretch"
    )

    st.plotly_chart(
        px.bar(
            summary,
            x="strategie",
            y="rendement_net_pct",
            color="strategie",
            title="Rendements nets comparés (%)"
        ),
        width="stretch"
    )

    choices = summary["strategie"].tolist()

    strategies = st.multiselect(
        "Stratégies à afficher",
        choices,
        default=[
            s for s in [
                best,
                "Buy_and_Hold",
                "Cash"
            ] if s in choices
        ],
        key="advanced_bt_strategies"
    )

    history = history[
        history["strategie"].isin(strategies)
    ].sort_values("Date").copy()

    st.plotly_chart(
        px.line(
            history,
            x="Date",
            y="capital",
            color="strategie",
            title="Évolution du capital (USD)"
        ),
        width="stretch"
    )

    history["peak"] = history.groupby(
        "strategie"
    )["capital"].cummax().clip(lower=100000)

    history["Drawdown_pct"] = (
        history["capital"] / history["peak"] - 1
    ) * 100

    st.plotly_chart(
        px.line(
            history,
            x="Date",
            y="Drawdown_pct",
            color="strategie",
            title="Drawdown (%)"
        ),
        width="stretch"
    )

    st.plotly_chart(
        px.line(
            history,
            x="Date",
            y="exposition",
            color="strategie",
            title="Exposition au marché (0 à 1)"
        ),
        width="stretch"
    )

    st.markdown("### Journal des transactions")

    trades = trades[
        trades["strategie"].isin(strategies)
    ]

    st.dataframe(
        trades,
        width="stretch"
    )

    st.download_button(
        "Exporter les transactions",
        trades.to_csv(index=False),
        file_name=f"transactions_{split}.csv",
        mime="text/csv",
        key="advanced_bt_export"
    )

    st.warning(
        "Simulation académique exploratoire. "
        "Faible exposition et nombre limité de transactions."
    )
