import streamlit as st
import pandas as pd
import plotly.express as px
import json


def show_backtesting(reports):

    st.subheader("Evaluation des performances de trading")
    st.caption("Ancien protocole D06 | Résultats B08 actualisés dans le dernier onglet")

    config = json.loads(
        (reports.parent / "configs/strategy_d06.json").read_text()
    )

    initial = config["initial_capital"]

    periode = st.selectbox(
        "Periode d'evaluation",
        ["Test final (2025-2026)", "Validation (2023-2024)"]
    )

    suffix = (
        "test_final" if periode.startswith("Test")
        else "validation"
    )

    equity = pd.read_csv(
        reports / f"D06_comparaison_{suffix}.csv",
        parse_dates=["Date"]
    ).sort_values("Date")

    metrics = pd.read_csv(
        reports / f"D06_metriques_{suffix}.csv"
    )

    bt = pd.read_csv(
        reports / f"D06_backtest_{suffix}.csv",
        parse_dates=["Date"]
    )

    trades = pd.read_csv(
        reports / f"D06_trades_{suffix}.csv",
        parse_dates=["Date", "date_signal"]
    )

    sensibilite = pd.read_csv(
        reports / "D06_sensibilite_couts.csv"
    )

    fixe = pd.read_csv(
        reports / "D06_sensibilite_signaux_fixes.csv"
    )

    sensibilite = sensibilite[
        sensibilite["Periode"] == suffix
    ]

    fixe = fixe[fixe["Periode"] == suffix]

    strategies = ["Strategie", "Buy_and_Hold", "Cash"]

    couleurs = {
        "Strategie": "#38BDF8",
        "Buy_and_Hold": "#22C55E",
        "Cash": "#94A3B8"
    }

    c1, c2, c3, c4 = st.columns(4)

    for col, nom, label in zip(
        [c1, c2, c3],
        strategies,
        ["Notre strategie", "Buy & Hold", "Cash"]
    ):

        capital = equity[nom].iloc[-1]
        rendement = (capital / initial - 1) * 100

        col.metric(
            label,
            f"${capital:,.2f}",
            f"{rendement:+.2f}%"
        )

    c4.metric("Transactions", len(trades))

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "Capital",
        "Risque et performances",
        "Frais et exposition",
        "Sensibilite aux couts",
        "Journal des transactions",
        "Backtesting hybride D06"
    ])

    with tab1:

        st.markdown("### Evolution du capital")

        fig = px.line(
            equity,
            x="Date",
            y=strategies,
            color_discrete_map=couleurs,
            labels={"value": "Capital USD", "variable": "Strategie"}
        )

        st.plotly_chart(fig, width="stretch")

        rendement = equity.copy()

        for nom in strategies:
            rendement[nom] = (
                rendement[nom] / initial - 1
            ) * 100

        st.plotly_chart(
            px.line(
                rendement,
                x="Date",
                y=strategies,
                color_discrete_map=couleurs,
                title="Rendements cumules (%)"
            ),
            width="stretch"
        )

        st.info(
            "Comparaison historique avec Buy & Hold "
            "sur EEM et conservation du capital en cash."
        )

    with tab2:

        st.markdown("### Indicateurs de performance")

        st.dataframe(
            metrics.round(4),
            hide_index=True,
            width="stretch"
        )

        drawdown = equity[["Date"]].copy()

        for nom in strategies:

            maximum = equity[nom].cummax().clip(lower=initial)

            drawdown[nom] = (
                equity[nom] / maximum - 1
            ) * 100

        st.plotly_chart(
            px.line(
                drawdown,
                x="Date",
                y=strategies,
                color_discrete_map=couleurs,
                title="Drawdown (%)"
            ),
            width="stretch"
        )

        st.plotly_chart(
            px.bar(
                metrics,
                x="Strategie",
                y=[
                    "Volatilite_annualisee_pct",
                    "Max_Drawdown_pct"
                ],
                barmode="group",
                title="Comparaison des risques (%)"
            ),
            width="stretch"
        )

        st.caption(
            "Annualisation sur 252 seances. "
            "Taux sans risque : 0%."
        )

        st.warning(
            "Une volatilite plus faible ne garantit pas "
            "une meilleure performance ajustee du risque."
        )

    with tab3:

        frais = trades["frais"].sum()
        slippage = trades["slippage"].sum()

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Frais", f"${frais:,.2f}")
        c2.metric("Slippage", f"${slippage:,.2f}")
        c3.metric("Couts totaux", f"${frais+slippage:,.2f}")
        c4.metric(
            "Exposition moyenne",
            f"{bt['exposition'].mean()*100:.2f}%"
        )

        exposition = bt.copy()
        exposition["Exposition_pct"] = (
            exposition["exposition"] * 100
        )

        st.plotly_chart(
            px.area(
                exposition,
                x="Date",
                y="Exposition_pct",
                title="Exposition du portefeuille en cloture (%)"
            ),
            width="stretch"
        )

        couts = bt[["Date"]].copy()

        couts["Frais"] = bt["frais"].cumsum()
        couts["Slippage"] = bt["slippage"].cumsum()
        couts["Total"] = couts["Frais"] + couts["Slippage"]

        st.plotly_chart(
            px.line(
                couts,
                x="Date",
                y=["Frais", "Slippage", "Total"],
                title="Couts cumules (USD)"
            ),
            width="stretch"
        )

    with tab4:

        st.markdown("### Sensibilite aux couts de transaction")

        st.write("Scenario 1 : adaptation du seuil de decision")

        st.dataframe(
            sensibilite.round(4),
            hide_index=True,
            width="stretch"
        )

        st.plotly_chart(
            px.bar(
                sensibilite,
                x="Multiplicateur_couts",
                y="Rendement_net_pct",
                title="Rendement net avec adaptation des signaux"
            ),
            width="stretch"
        )

        st.write("Scenario 2 : signaux fixes")

        st.dataframe(
            fixe.round(4),
            hide_index=True,
            width="stretch"
        )

        st.plotly_chart(
            px.bar(
                fixe,
                x="Couts",
                y="Rendement_net_pct",
                title="Impact des couts a signaux identiques"
            ),
            width="stretch"
        )

        st.caption(
            "x1 : couts normaux. x2 : frais et slippage doubles."
        )

    with tab5:

        st.markdown("### Journal des transactions simulees")

        st.dataframe(
            trades,
            width="stretch",
            hide_index=True
        )

        st.download_button(
            "Exporter les transactions",
            trades.to_csv(index=False),
            file_name=f"backtest_trades_{suffix}.csv",
            mime="text/csv"
        )

        st.download_button(
            "Exporter les performances",
            metrics.to_csv(index=False),
            file_name=f"backtest_metrics_{suffix}.csv",
            mime="text/csv"
        )

        st.download_button(
            "Exporter le capital",
            equity.to_csv(index=False),
            file_name=f"backtest_equity_{suffix}.csv",
            mime="text/csv"
        )

    st.caption(
        "Simulation academique : prix ajustes, "
        "quantites fractionnaires, aucun argent reel."
    )


    with tab6:
        from dashboard.advanced_experiments import show_advanced_backtesting
        show_advanced_backtesting(reports)
        st.divider()
        from dashboard.b08_experiments import show_b08_backtesting
        show_b08_backtesting(reports)
