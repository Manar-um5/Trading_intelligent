import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from decision_d08 import generate_signal
from calendar_d08 import verify_freshness
from market_data_d08 import validate_data, synchronize
from features_d08 import build_features, FEATURES
from prediction_d08 import compute_var


class TestDecisionD08(unittest.TestCase):

    def signal(self, rendement, var, position=False):

        return generate_signal({
            "prediction_MLP_pct": rendement,
            "VaR_95_pct": var
        }, in_position=position)

    def test_buy(self):
        self.assertEqual(
            self.signal(0.5, 2.0)["signal"], "BUY"
        )

    def test_sell(self):
        self.assertEqual(
            self.signal(0.1, 4.0, True)["signal"], "SELL"
        )

    def test_hold_cash(self):
        self.assertEqual(
            self.signal(0.1, 4.0)["signal"], "HOLD"
        )

    def test_hold_position(self):
        self.assertEqual(
            self.signal(0.5, 2.0, True)["signal"], "HOLD"
        )

    def test_return_threshold(self):
        self.assertFalse(
            self.signal(0.2, 2.0)["eligible"]
        )

    def test_risk_threshold(self):
        self.assertTrue(
            self.signal(0.5, 2.5)["eligible"]
        )

    def test_excessive_risk(self):
        self.assertFalse(
            self.signal(0.5, 2.5001)["eligible"]
        )

    def test_invalid_prediction(self):
        with self.assertRaises(ValueError):
            self.signal(np.nan, 2.0)

    def test_invalid_var(self):
        with self.assertRaises(ValueError):
            self.signal(0.5, -1.0)


class TestCalendarD08(unittest.TestCase):

    def test_weekend(self):

        result = verify_freshness(
            "2026-12-11",
            now="2026-12-13T10:00:00Z"
        )

        self.assertTrue(result["freshness_verified"])

        self.assertEqual(
            result["date_execution_cible"],
            "2026-12-14"
        )

    def test_stale_data(self):

        with self.assertRaises(ValueError):
            verify_freshness(
                "2026-12-10",
                now="2026-12-13T10:00:00Z"
            )

    def test_future_data(self):

        with self.assertRaises(ValueError):
            verify_freshness(
                "2026-12-14",
                now="2026-12-13T10:00:00Z"
            )

    def test_market_already_open(self):

        with self.assertRaises(ValueError):
            verify_freshness(
                "2026-12-11",
                now="2026-12-14T15:00:00Z"
            )

    def test_christmas_holiday(self):

        result = verify_freshness(
            "2026-12-24",
            now="2026-12-25T12:00:00Z"
        )

        self.assertEqual(
            result["date_execution_cible"],
            "2026-12-28"
        )


class TestMarketDataD08(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.eem = pd.read_csv(
            ROOT / "data/raw/EEM_20261114_162515.csv"
        )

        cls.spy = pd.read_csv(
            ROOT / "data/raw/SPY_20261114_162515.csv"
        )

    def test_valid_data(self):

        result = validate_data(self.eem)

        self.assertEqual(len(result), len(self.eem))

    def test_duplicate_dates(self):

        duplicate = pd.concat([
            self.eem,
            self.eem.iloc[[0]]
        ])

        with self.assertRaises(ValueError):
            validate_data(duplicate)

    def test_negative_price(self):

        invalid = self.eem.copy()
        invalid.loc[0, "Close"] = -1

        with self.assertRaises(ValueError):
            validate_data(invalid)

    def test_missing_column(self):

        invalid = self.eem.drop(columns=["Volume"])

        with self.assertRaises(ValueError):
            validate_data(invalid)

    def test_unsynchronized_data(self):

        with self.assertRaises(ValueError):
            synchronize(
                self.eem,
                self.spy.iloc[:-1]
            )

    def test_features_count(self):

        df = build_features(self.eem, self.spy)

        self.assertEqual(len(FEATURES), 15)

        self.assertTrue(
            np.isfinite(df[FEATURES].to_numpy()).all()
        )

    def test_no_future_leakage(self):

        full = build_features(
            self.eem, self.spy
        )

        partial = build_features(
            self.eem.iloc[:-10],
            self.spy.iloc[:-10]
        )

        expected = full[
            full["Date"] <= partial["Date"].max()
        ]

        np.testing.assert_allclose(
            partial[FEATURES].to_numpy(),
            expected[FEATURES].to_numpy(),
            atol=1e-10,
            rtol=1e-10
        )


class TestRiskD08(unittest.TestCase):

    def test_var_order(self):

        var95, var99 = compute_var(2.0)

        self.assertGreater(var95, 0)
        self.assertGreater(var99, var95)

    def test_var_scaling(self):

        a = compute_var(1.0)
        b = compute_var(2.0)

        np.testing.assert_allclose(
            np.array(a) * 2,
            np.array(b)
        )


if __name__ == "__main__":
    unittest.main()
