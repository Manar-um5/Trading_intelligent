from datetime import datetime, timezone
from uuid import uuid4
import pandas as pd
import streamlit as st


def show_market_update(root, ticker):

    st.subheader("Actualisation des données")

    st.caption(
        "Source : Yahoo Finance. "
        "Les données historiques restent inchangées."
    )

    if st.button(f"Actualiser les données {ticker}"):

        try:
            import yfinance as yf

            with st.spinner("Téléchargement en cours..."):

                df = yf.Ticker(ticker).history(
                    start="2018-01-01",
                    end=datetime.now(timezone.utc).date().isoformat(),
                    auto_adjust=False,
                    raise_errors=True,
                    timeout=30
                )

                if df.empty:
                    raise ValueError("Aucune donnée reçue.")

                df = df.reset_index()

                required = [
                    "Date", "Open", "High", "Low",
                    "Close", "Adj Close", "Volume"
                ]

                if not set(required).issubset(df.columns):
                    raise ValueError("Colonnes manquantes.")

                df = df[required].sort_values("Date")

                if df["Date"].duplicated().any():
                    raise ValueError("Dates dupliquées.")

                if df.isna().any().any():
                    raise ValueError("Valeurs manquantes.")

                if (df[required[1:6]] <= 0).any().any():
                    raise ValueError("Prix invalides.")

                if (df["Volume"] < 0).any():
                    raise ValueError("Volume invalide.")

                output = root / "data" / "updates"
                output.mkdir(parents=True, exist_ok=True)

                stamp = datetime.now(timezone.utc).strftime(
                    "%Y%m%d_%H%M%S"
                )

                filename = output / (
                    f"{ticker}_{stamp}_{uuid4().hex[:8]}.csv"
                )

                df.to_csv(filename, index=False)

            st.success("Actualisation réussie !")
            st.write("Snapshot :", filename.name)
            st.write("Nombre de séances :", len(df))
            st.write("Dernière date :", str(df["Date"].max()))

        except Exception as e:
            if "Too Many Requests" in str(e) or "Rate limited" in str(e):
                st.warning(
                    "Yahoo Finance limite temporairement les requetes. "
                    "Veuillez reessayer plus tard. "
                    "Les donnees historiques restent disponibles."
                )
            else:
                st.error(f"Actualisation impossible : {e}")

    files = sorted(
        (root / "data/updates").glob(f"{ticker}_*.csv")
    )

    if files:

        selected = st.selectbox(
            "Snapshots actualisés",
            files,
            format_func=lambda p: p.name,
            index=len(files)-1
        )

        df = pd.read_csv(selected)

        st.dataframe(df.tail(10), use_container_width=True)

        st.download_button(
            "Exporter les données actualisées",
            df.to_csv(index=False),
            file_name=selected.name,
            mime="text/csv"
        )
