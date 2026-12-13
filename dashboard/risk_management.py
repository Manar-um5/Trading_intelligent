import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json


def show_risk_management(reports):

    st.subheader("Gestion et contrôle des risques")
    st.caption("B08 - EEM | GARCH, VaR et Expected Shortfall")

    df = pd.read_csv(
        reports / "D04_previsions_test_final.csv",
        parse_dates=["Date"]
    ).sort_values("Date")

    config = json.loads(
        (reports.parent / "configs" / "strategy_d06.json").read_text()
    )

    niveau = st.selectbox(
        "Niveau de confiance",
        [95, 99]
    )

    var = f"VaR_{niveau}_pct"
    es = f"ES_{niveau}_pct"
    exception = f"exception_{niveau}"

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Volatilité moyenne",
        f"{df['volatilite_prevue_pct'].mean():.2f}%"
    )

    c2.metric(
        f"VaR moyenne {niveau}%",
        f"{df[var].mean():.2f}%"
    )

    c3.metric(
        f"ES moyen {niveau}%",
        f"{df[es].mean():.2f}%"
    )

    c4.metric(
        "Exceptions VaR",
        int(df[exception].sum())
    )

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "GARCH historique",
        "VaR et ES historiques",
        "Validation historique",
        "Contraintes historiques",
        "Comparaison GARCH et Deep Learning"
    ])

    with tab1:

        st.markdown("### Comparaison GARCH et GJR-GARCH")

        comparaison = pd.read_csv(
            reports / "D04_validation_GARCH_GJR.csv"
        )

        st.dataframe(comparaison, width="stretch")

        st.plotly_chart(
            px.bar(
                comparaison,
                x="modele",
                y="QLIKE",
                title="Comparaison QLIKE sur validation"
            ),
            width="stretch"
        )

        st.success(
            "Ancien protocole : GARCH retenu, QLIKE et MSE "
            "inférieures à celles de GJR-GARCH."
        )

        st.markdown("### Volatilité conditionnelle prévue")

        st.plotly_chart(
            px.line(
                df,
                x="Date",
                y="volatilite_prevue_pct",
                title="Prévisions GARCH - Test final",
                labels={
                    "volatilite_prevue_pct": "Volatilité (%)"
                }
            ),
            width="stretch"
        )

        historique = pd.read_csv(
            reports / "D04_volatilite_GARCH.csv",
            parse_dates=["Date"]
        )

        with st.expander("Historique de la volatilité GARCH"):

            st.caption(
                "Volatilité historique estimée, "
                "distincte des prévisions hors échantillon."
            )

            st.plotly_chart(
                px.line(
                    historique,
                    x="Date",
                    y="volatilite_garch_pct",
                    title="Historique de la volatilité"
                ),
                width="stretch"
            )

    with tab2:

        st.markdown(f"### VaR et Expected Shortfall à {niveau}%")

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            x=df["Date"],
            y=df["rendement"],
            name="Rendement réel",
            mode="lines"
        ))

        fig.add_trace(go.Scatter(
            x=df["Date"],
            y=-df[var],
            name=f"Seuil VaR {niveau}%",
            line=dict(color="orange")
        ))

        fig.add_trace(go.Scatter(
            x=df["Date"],
            y=-df[es],
            name=f"Seuil ES {niveau}%",
            line=dict(color="red")
        ))

        depassements = df[df[exception]]

        fig.add_trace(go.Scatter(
            x=depassements["Date"],
            y=depassements["rendement"],
            name="Exceptions VaR",
            mode="markers",
            marker=dict(color="red", size=8)
        ))

        fig.update_layout(
            title="Rendements et seuils de pertes",
            yaxis_title="Rendement (%)"
        )

        st.plotly_chart(fig, width="stretch")

        st.markdown("### Séances avec dépassement de la VaR")

        st.dataframe(
            depassements[["Date", "rendement", var, es]],
            width="stretch"
        )

        st.caption(
            "La VaR représente un quantile de perte. "
            "L'ES estime la perte moyenne dans la queue "
            "de distribution au-delà de la VaR."
        )

    with tab3:

        st.markdown("### Test de Kupiec")

        resultats = pd.read_csv(
            reports / "D04_resultats_test_final.csv"
        )

        st.dataframe(resultats, width="stretch")

        taux = resultats.copy()

        taux["Confiance"] = (
            taux["confiance"] * 100
        ).round().astype(int).astype(str) + "%"

        taux["taux_observe"] *= 100
        taux["taux_attendu"] *= 100

        st.plotly_chart(
            px.bar(
                taux,
                x="Confiance",
                y=["taux_observe", "taux_attendu"],
                barmode="group",
                title="Exceptions observées et attendues",
                labels={"value": "Taux (%)"}
            ),
            width="stretch"
        )

        st.markdown("### Test de Christoffersen")

        complet = pd.read_csv(
            reports / "D04_backtesting_final_complet.csv"
        )

        st.dataframe(complet, width="stretch")

        st.success(
            "Les tests de Kupiec et Christoffersen "
            "ne rejettent pas le modèle au seuil de 5%."
        )

        st.markdown("### Evaluation de l'Expected Shortfall")

        st.dataframe(
            complet[[
                "niveau",
                "exceptions",
                "perte_moyenne_pct",
                "ES_moyen_exceptions_pct",
                "ecart_perte_ES_pct"
            ]],
            width="stretch"
        )

        st.warning(
            "Sur le test final, les pertes moyennes lors "
            "des exceptions dépassent les ES moyens prévus. "
            "Le risque extrême peut donc être sous-estimé."
        )

    with tab4:

        st.markdown("### Paramètres de risque - D06")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Capital initial",
            f"${config['initial_capital']:,.0f}"
        )

        c2.metric(
            "Exposition maximale",
            f"{config['max_exposure'] * 100:.0f}%"
        )

        c3.metric(
            "VaR 95% maximale autorisée",
            f"{config['max_var95_pct']:.2f}%"
        )

        st.write(
            "Vente à découvert :",
            "Autorisée" if config["allow_short_selling"]
            else "Interdite"
        )

        st.write(
            "Effet de levier :",
            "Autorisé" if config["allow_leverage"]
            else "Interdit"
        )

        seuil = config["max_var95_pct"]

        fig = px.line(
            df,
            x="Date",
            y="VaR_95_pct",
            title="Contrôle du seuil de risque de la stratégie"
        )

        fig.add_hline(
            y=seuil,
            line_dash="dash",
            line_color="red",
            annotation_text=f"Limite : {seuil}%"
        )

        st.plotly_chart(fig, width="stretch")

        bloquees = int((df["VaR_95_pct"] > seuil).sum())

        st.metric(
            "Séances non admissibles selon le filtre VaR",
            bloquees
        )

        st.info(
            "Une VaR supérieure au seuil empêche une "
            "nouvelle prise de position et déclenche "
            "une sortie si une position est ouverte."
        )

        st.caption(
            "Le filtre VaR utilise des rendements "
            "clôture à clôture comme approximation du risque."
        )

        st.markdown("### Exposition réelle simulée - D06")

        backtest = pd.read_csv(
            reports / "D06_backtest_test_final.csv",
            parse_dates=["Date"]
        )

        backtest["exposition_pct"] = (
            backtest["exposition"] * 100
        )

        st.plotly_chart(
            px.line(
                backtest,
                x="Date",
                y="exposition_pct",
                title="Exposition du portefeuille (%)"
            ),
            width="stretch"
        )

    st.download_button(
        "Exporter les prévisions de risque",
        df.to_csv(index=False),
        file_name="risk_management_EEM.csv",
        mime="text/csv"
    )



    with tab5:
        from dashboard.advanced_experiments import show_advanced_risk
        show_advanced_risk(reports)
        st.divider()
        from dashboard.b08_experiments import show_b08_risk
        show_b08_risk(reports)
