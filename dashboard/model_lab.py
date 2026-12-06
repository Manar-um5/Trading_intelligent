import streamlit as st
import pandas as pd
import plotly.express as px


def show_model_lab(reports):

    st.subheader("Laboratoire des modèles prédictifs")
    st.caption("B08 - EEM | Econométrie, ML et Deep Learning")

    tab1, tab2, tab3 = st.tabs([
        "Econométrie - D03",
        "Machine Learning - D05",
        "Prévisions et résidus"
    ])

    with tab1:

        st.markdown("### Comparaison des modèles économétriques")

        df = pd.read_csv(
            reports / "D03_comparaison_finale_EEM.csv"
        )

        st.dataframe(df, use_container_width=True)

        st.plotly_chart(
            px.bar(
                df, x="Modele", y=["MAE", "RMSE"],
                barmode="group",
                title="Comparaison des erreurs de prévision"
            ),
            use_container_width=True
        )

        st.info("Modèle retenu dans D03 : Naïf")

        st.markdown("### Diagnostic des résidus ARIMA")

        diag = pd.read_csv(
            reports / "D03_diagnostics_ARIMA_EEM.csv"
        )

        diag = diag.rename(
            columns={diag.columns[0]: "Lag"}
        )

        st.dataframe(diag, use_container_width=True)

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

        st.plotly_chart(fig, use_container_width=True)

    with tab2:

        st.markdown("### Régression - Test final")

        reg = pd.read_csv(
            reports / "D05_test_final_regression.csv"
        )

        st.dataframe(reg, use_container_width=True)

        st.plotly_chart(
            px.bar(
                reg, x="modele", y=["RMSE", "MAE"],
                barmode="group",
                title="Ridge vs Baseline zéro"
            ),
            use_container_width=True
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

        st.dataframe(clf.round(2), use_container_width=True)

        st.plotly_chart(
            px.bar(
                clf, x="modele", y=metrics,
                barmode="group",
                title="Comparaison des performances",
                labels={"value": "Score (%)"}
            ),
            use_container_width=True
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
                use_container_width=True
            )

            st.plotly_chart(
                px.line(
                    pred, x="Date", y="residu",
                    title="Evolution des résidus (%)"
                ),
                use_container_width=True
            )

            st.plotly_chart(
                px.histogram(
                    pred, x="residu", nbins=50,
                    title="Distribution des résidus"
                ),
                use_container_width=True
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

            st.plotly_chart(fig, use_container_width=True)

            st.plotly_chart(
                px.scatter(
                    pred, x="Date",
                    y=["direction_reelle", prediction],
                    title="Direction réelle et prédite"
                ),
                use_container_width=True
            )

        st.dataframe(pred, use_container_width=True)

        st.download_button(
            "Exporter les prévisions CSV",
            pred.to_csv(index=False),
            file_name=f"previsions_{model}.csv",
            mime="text/csv"
        )

