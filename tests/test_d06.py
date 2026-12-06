import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from strategy_d06 import decision
from backtest_d06 import (
    backtest,
    charger_donnees_validation,
    config
)


class TestD06(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.df = charger_donnees_validation()
        cls.historique, cls.trades = backtest(cls.df)

    def test_01_buy(self):
        self.assertEqual(
            decision(0.30, 0.60, 1.50, False),
            "BUY"
        )

    def test_02_rendement_insuffisant(self):
        self.assertEqual(
            decision(0.10, 0.60, 1.50, False),
            "HOLD"
        )

    def test_03_probabilite_insuffisante(self):
        self.assertEqual(
            decision(0.30, 0.50, 1.50, False),
            "HOLD"
        )

    def test_04_risque_eleve(self):
        self.assertEqual(
            decision(0.30, 0.60, 2.50, False),
            "HOLD"
        )

    def test_05_sell(self):
        self.assertEqual(
            decision(-0.10, 0.40, 2.50, True),
            "SELL"
        )

    def test_06_hold(self):
        self.assertEqual(
            decision(0.30, 0.60, 1.50, True),
            "HOLD"
        )

    def test_07_absence_levier(self):
        self.assertTrue(
            (self.historique["cash"] >= -1e-8).all()
        )

    def test_08_absence_short(self):
        self.assertTrue(
            (self.historique["quantite"] >= 0).all()
        )

    def test_09_calendrier(self):
        self.assertTrue(
            (self.df["date_signal"] < self.df["Date"]).all()
        )

        self.assertTrue(
            self.df["Date"].is_monotonic_increasing
        )

        self.assertFalse(
            self.df["Date"].duplicated().any()
        )

        prix = pd.read_csv(
            ROOT / "data/raw/EEM_20261114_162515.csv",
            parse_dates=["Date"]
        ).sort_values("Date")

        prix["precedente"] = prix["Date"].shift(1)

        controle = self.df.merge(
            prix[["Date", "precedente"]],
            on="Date",
            validate="one_to_one"
        )

        self.assertEqual(len(controle), len(self.df))

        self.assertTrue(
            (controle["date_signal"] ==
             controle["precedente"]).all()
        )

    def test_10_frais_slippage(self):
        trades = self.trades.merge(
            self.df[["Date", "Open_adj"]],
            on="Date",
            validate="many_to_one"
        )

        self.assertGreater(len(trades), 0)

        frais_attendus = (
            trades["montant"] * config["transaction_fee"]
        )

        prix_attendus = trades["Open_adj"] * np.where(
            trades["action"] == "BUY",
            1 + config["slippage"],
            1 - config["slippage"]
        )

        slippage_attendu = trades["quantite"] * abs(
            prix_attendus - trades["Open_adj"]
        )

        np.testing.assert_allclose(
            trades["frais"], frais_attendus
        )

        np.testing.assert_allclose(
            trades["prix_execution"], prix_attendus
        )

        np.testing.assert_allclose(
            trades["slippage"], slippage_attendu
        )

    def test_11_exposition(self):
        self.assertTrue(
            (self.historique["exposition"] <=
             config["max_exposure"] + 1e-8).all()
        )

    def test_12_independance_signaux(self):
        copie = self.df.copy()

        copie["rendement_reel"] = 9999
        copie["direction_reelle"] = 0
        copie["rendement"] = -9999

        copie["Adj Close"] *= 1.5

        historique_modifie, _ = backtest(copie)

        self.assertEqual(
            self.historique["signal"].tolist(),
            historique_modifie["signal"].tolist()
        )

    def test_13_couts_doubles(self):
        self.assertEqual(
            decision(0.30, 0.60, 1.50, False, 1),
            "BUY"
        )

        self.assertEqual(
            decision(0.30, 0.60, 1.50, False, 2),
            "HOLD"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
