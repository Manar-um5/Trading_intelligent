import streamlit as st
import pandas as pd
import plotly.express as px


def show_model_lab(reports):

    st.subheader("Laboratoire des modèles prédictifs")
    st.caption("B08 - EEM | Econométrie, ML et Deep Learning")

    tab1, tab2, tab3, tab4 = st.tabs([
        "D03 historique",
        "D05 historique",
        "Prévisions et résidus",
        "Modèles améliorés D03-D05"
    ])

    with tab1:

        st.markdown("### Comparaison des modèles économétriques")

        df = pd.read_csv(
            reports / "D03_comparaison_finale_EEM.csv"
        )

        st.dataframe(df, width="stretch")

        st.plotly_chart(
            px.bar(
                df, x="Modele", y=["MAE", "RMSE"],
                barmode="group",
                title="Comparaison des erreurs de prévision"
            ),
            width="stretch"
        )

        st.info("Ancien protocole D03 : modèle naïf")

        st.markdown("### Diagnostic des résidus ARIMA")

        diag = pd.read_csv(
            reports / "D03_diagnostics_ARIMA_EEM.csv"
        )

        diag = diag.rename(
            columns={diag.columns[0]: "Lag"}
        )

        st.dataframe(diag, width="stretch")

        fig = px.bar(
            diag, x="Lag", y="lb_pvalue",
            title="Test de Ljung-Box"
        )

        fig.add_hline(
            y=0.05,
            line_dash="dash",
            line_color="red",
            annotation_text="Seuil 5 %"
        )

        st.plotly_chart(fig, width="stretch")

    with tab2:

        st.markdown("### Régression - Test final")

        reg = pd.read_csv(
            reports / "D05_test_final_regression.csv"
        )

        st.dataframe(reg, width="stretch")

        st.plotly_chart(
            px.bar(
                reg, x="modele", y=["RMSE", "MAE"],
                barmode="group",
                title="Ridge vs Baseline zéro"
            ),
            width="stretch"
        )

        st.warning(
            "Ridge ne dépasse pas la baseline zéro "
            "sur le test final."
        )

        st.markdown("### Classification - Test final")

        clf = pd.read_csv(
            reports / "D05_test_final_classification.csv"
        )

        metrics = ["Accuracy", "Balanced_Accuracy", "F1"]
        clf[metrics] = clf[metrics] * 100

        st.dataframe(clf.round(2), width="stretch")

        st.plotly_chart(
            px.bar(
                clf, x="modele", y=metrics,
                barmode="group",
                title="Comparaison des performances",
                labels={"value": "Score (%)"}
            ),
            width="stretch"
        )

        st.caption(
            "Aucune sélection de modèle sur le test final."
        )

    with tab3:

        model = st.selectbox(
            "Sélectionner un modèle",
            ["Naïf", "Ridge", "Logistic", "RandomForest", "MLP"]
        )

        if model == "Naïf":

            pred = pd.read_csv(
                reports / "D03_predictions_test_final_EEM.csv",
                parse_dates=["Date"]
            )

            prediction = "prediction_naive"

        else:

            pred = pd.read_csv(
                reports / "D05_predictions_test.csv",
                parse_dates=["Date"]
            )

            prediction = f"prediction_{model}"

        if model in ["Naïf", "Ridge"]:

            pred["residu"] = (
                pred["rendement_reel"] - pred[prediction]
            )

            st.plotly_chart(
                px.line(
                    pred, x="Date",
                    y=["rendement_reel", prediction],
                    title="Rendements réels et prévus (%)"
                ),
                width="stretch"
            )

            st.plotly_chart(
                px.line(
                    pred, x="Date", y="residu",
                    title="Evolution des résidus (%)"
                ),
                width="stretch"
            )

            st.plotly_chart(
                px.histogram(
                    pred, x="residu", nbins=50,
                    title="Distribution des résidus"
                ),
                width="stretch"
            )

        else:

            proba = f"probabilite_hausse_{model}"

            fig = px.line(
                pred, x="Date", y=proba,
                title=f"{model} - Probabilité de hausse"
            )

            fig.add_hline(
                y=0.5,
                line_dash="dash",
                line_color="orange"
            )

            st.plotly_chart(fig, width="stretch")

            st.plotly_chart(
                px.scatter(
                    pred, x="Date",
                    y=["direction_reelle", prediction],
                    title="Direction réelle et prédite"
                ),
                width="stretch"
            )

        st.dataframe(pred, width="stretch")

        st.download_button(
            "Exporter les prévisions CSV",
            pred.to_csv(index=False),
            file_name=f"previsions_{model}.csv",
            mime="text/csv"
        )



    with tab4:
        from dashboard.model_experiments import (
            show_model_experiments
        )

        show_model_experiments(reports)
        st.divider()
        from dashboard.b08_experiments import show_b08_features
        show_b08_features(reports)

