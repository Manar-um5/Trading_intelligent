from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px


def show_model_experiments(reports):

    base = Path(reports) / "experiments"

    st.subheader("Modèles améliorés — D03 et D05")

    st.caption(
        "Sélection sur validation et évaluation "
        "sur test chronologique."
    )

    sections = {
        "Prophet — D03": {
            "validation": "D03/D03_comparaison_prophet.csv",
            "test": "D03/D03_comparaison_test_final.csv",
            "metric": "RMSE"
        },
        "Régression — D05": {
            "validation": "D05/D05_comparaison_regression.csv",
            "test": "D05/D05_comparaison_test_final.csv",
            "metric": "RMSE"
        },
        "Classification — D05": {
            "validation": "D05/D05_comparaison_classification.csv",
            "test": "D05/D05_classification_test_final.csv",
            "metric": "Brier"
        }
    }

    section = st.selectbox(
        "Famille de modèles",
        list(sections),
        key="d07_model_family"
    )

    split = st.radio(
        "Échantillon",
        ["validation", "test"],
        horizontal=True,
        key="d07_model_split"
    )

    settings = sections[section]
    path = base / settings[split]

    if not path.exists():
        st.error(f"Rapport introuvable : {path.name}")
        return

    df = pd.read_csv(path)

    st.caption(f"Source : {path.name}")

    if "historique" in df.columns:

        histories = sorted(
            df["historique"].dropna().unique().tolist()
        )

        selected = st.multiselect(
            "Historiques d'entraînement",
            histories,
            default=histories,
            key=f"d07_history_{section}_{split}"
        )

        df = df[df["historique"].isin(selected)]

    if "configuration" in df.columns:

        configs = sorted(
            df["configuration"].dropna().unique().tolist()
        )

        selected = st.multiselect(
            "Groupes de features",
            configs,
            default=configs,
            key=f"d07_features_{section}_{split}"
        )

        df = df[df["configuration"].isin(selected)]

    if df.empty:
        st.warning("Aucun résultat pour ces filtres.")
        return

    model_col = next(
        (c for c in df.columns
         if c.lower() == "modele"),
        None
    )

    numeric = df.select_dtypes(
        include="number"
    ).columns.tolist()

    excluded = {
        "historique", "observations",
        "nombre_features", "train_size", "test_size"
    }

    metrics = [
        c for c in numeric
        if c.lower() not in excluded
    ]

    if model_col and metrics:

        preferred = next(
            (c for c in metrics
             if settings["metric"].lower() in c.lower()),
            metrics[0]
        )

        metric = st.selectbox(
            "Métrique",
            metrics,
            index=metrics.index(preferred),
            key=f"d07_metric_{section}_{split}"
        )

        plot_df = df.copy()

        plot_df["Experimentation"] = (
            plot_df[model_col].astype(str)
        )

        for col in ["historique", "configuration"]:
            if col in plot_df.columns:
                plot_df["Experimentation"] += (
                    " | " + plot_df[col].astype(str)
                )

        st.plotly_chart(
            px.bar(
                plot_df,
                x="Experimentation",
                y=metric,
                color=model_col,
                title=f"{metric} — {split}",
                hover_data=[
                    c for c in [
                        "historique", "configuration"
                    ] if c in plot_df.columns
                ]
            ),
            width="stretch"
        )

    st.dataframe(df, width="stretch")

    st.download_button(
        "Exporter les résultats",
        df.to_csv(index=False),
        file_name=path.name,
        mime="text/csv",
        key="d07_export_models"
    )

    if split == "test":
        st.warning(
            "Résultats exploratoires. "
            "Aucune optimisation des modèles "
            "sur cet échantillon."
        )

    st.divider()
    st.markdown("### Prévisions finales")

    model_files = {
        "Prophet": (
            "D03/D03_predictions_test_final.csv"
        ),
        "Régression ML": (
            "D05/D05_predictions_test_final.csv"
        ),
        "Classification ML": (
            "D05/D05_predictions_classification_test_final.csv"
        )
    }

    choice = st.selectbox(
        "Prévisions à visualiser",
        list(model_files),
        key="d07_predictions"
    )

    pred_path = base / model_files[choice]

    if not pred_path.exists():
        st.warning("Prévisions indisponibles.")
        return

    pred = pd.read_csv(
        pred_path, parse_dates=["Date"]
    )

    if "modele" in pred.columns:

        model = st.selectbox(
            "Modèle",
            sorted(pred["modele"].unique()),
            key="d07_prediction_model"
        )

        pred = pred[pred["modele"] == model]

    pred = pred.sort_values("Date")

    if choice == "Classification ML":

        cols = [
            "direction_reelle",
            "probabilite_hausse"
        ]

    elif choice == "Prophet":

        cols = [
            "rendement_reel",
            "prediction_prophet"
        ]

    else:

        cols = [
            "rendement_reel",
            "prediction"
        ]

    cols = [c for c in cols if c in pred.columns]

    if cols:
        st.plotly_chart(
            px.line(
                pred, x="Date", y=cols,
                title="Observations et prévisions"
            ),
            width="stretch"
        )

    st.dataframe(pred, width="stretch")
