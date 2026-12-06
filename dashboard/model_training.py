import streamlit as st
import pandas as pd
import plotly.express as px
import subprocess
import json
import os

from pathlib import Path


def show_model_training(reports):

    st.subheader("Entrainement interactif des modeles")

    st.info(
        "Entrainement sur Train et evaluation sur Validation. "
        "Les resultats officiels D03-D06 restent inchanges."
    )

    root = reports.parent

    default_python = str(
        Path.home() /
        "miniforge3/envs/quantlab_d03/bin/python3.11"
    )

    python_ml = st.text_input(
        "Interpreteur Python pour les modeles",
        value=os.environ.get("QUANTLAB_ML_PYTHON", default_python)
    )

    modele = st.selectbox(
        "Modele a entrainer",
        ["Naif", "ARIMA", "Ridge",
         "Logistic", "RandomForest", "MLP"]
    )

    if st.button("Lancer l'entrainement", type="primary"):

        try:

            with st.spinner("Entrainement en cours..."):

                result = subprocess.run(
                    [
                        python_ml,
                        str(root / "src/demo_training_d07.py"),
                        modele
                    ],
                    cwd=root,
                    capture_output=True,
                    text=True,
                    timeout=300,
                    check=True
                )

                output = Path(
                    result.stdout.strip().splitlines()[-1]
                )

                st.session_state["training_output"] = str(output)

            st.success("Entrainement termine avec succes !")

        except subprocess.CalledProcessError as e:

            st.error("Erreur pendant l'entrainement.")
            st.code(e.stderr)

        except Exception as e:

            st.error(str(e))

    dossiers = sorted(
        [
            p for p in (reports / "demo_training").glob("*")
            if (p / "metrics.json").is_file()
            and (p / "predictions.csv").is_file()
        ],
        key=lambda p: p.stat().st_mtime
    )

    if not dossiers:
        return

    dernier = st.session_state.get("training_output")

    index = next(
        (i for i, p in enumerate(dossiers) if str(p) == dernier),
        len(dossiers) - 1
    )

    output = st.selectbox(
        "Resultats des entrainements",
        dossiers,
        index=index,
        format_func=lambda p: p.name
    )

    metrics = json.loads(
        (output / "metrics.json").read_text()
    )

    pred = pd.read_csv(
        output / "predictions.csv",
        parse_dates=["Date"]
    )

    st.markdown("### Resultats : " + metrics["modele"])

    c1, c2, c3 = st.columns(3)

    c1.metric("Train", metrics["train"])
    c2.metric("Validation", metrics["validation"])
    c3.metric(
        "Temps d'execution",
        f"{metrics['temps_secondes']:.2f} s"
    )

    if "RMSE" in metrics:

        c1, c2 = st.columns(2)

        c1.metric("RMSE", f"{metrics['RMSE']:.4f}")
        c2.metric("MAE", f"{metrics['MAE']:.4f}")

    else:

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Accuracy",
            f"{metrics['Accuracy']*100:.2f}%"
        )

        c2.metric(
            "Balanced Accuracy",
            f"{metrics['Balanced_Accuracy']*100:.2f}%"
        )

        c3.metric("F1", f"{metrics['F1']:.4f}")

    st.plotly_chart(
        px.line(
            pred, x="Date",
            y=["reel", "prediction"],
            title="Valeurs reelles et predictions"
        ),
        use_container_width=True
    )

    if "residu" in pred.columns:

        st.plotly_chart(
            px.histogram(
                pred, x="residu", nbins=50,
                title="Distribution des residus"
            ),
            use_container_width=True
        )

    if "probabilite_hausse" in pred.columns:

        st.plotly_chart(
            px.line(
                pred, x="Date",
                y="probabilite_hausse",
                title="Probabilite de hausse"
            ),
            use_container_width=True
        )

    st.dataframe(pred, use_container_width=True)

    st.download_button(
        "Exporter les predictions",
        pred.to_csv(index=False),
        file_name=f"{metrics['modele']}_validation.csv",
        mime="text/csv"
    )

    st.download_button(
        "Exporter les metriques",
        json.dumps(metrics, indent=4),
        file_name=f"{metrics['modele']}_metrics.json",
        mime="application/json"
    )
