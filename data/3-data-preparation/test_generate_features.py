"""Deterministic checks for forecast-time engineered features."""

from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from generate_features import generate_new_features


class GenerateNewFeaturesTest(unittest.TestCase):
    def setUp(self) -> None:
        row_count = 110
        table = pd.DataFrame(
            {
                "lmp": np.arange(row_count, dtype=float),
                "load_local": np.full(row_count, 10.0),
                "solar_local": np.full(row_count, 3.0),
                "fuel_price": 1000.0 + np.arange(row_count),
            }
        )
        self.features = {
            feature.name: feature.values
            for feature in generate_new_features(table)
        }

    def test_registry_order_is_append_only(self) -> None:
        self.assertEqual(
            list(self.features),
            [
                "residual_load_local_candidate",
                "lmp_lag_48",
                "fuel_price_last",
                "lmp_mean_last_24",
                "lmp_std_last_24",
            ],
        )

    def test_target_relative_lag_and_residual_load(self) -> None:
        residual = self.features["residual_load_local_candidate"]
        lag = self.features["lmp_lag_48"]
        self.assertTrue((residual == 7.0).all())
        self.assertTrue(lag.iloc[:48].isna().all())
        self.assertEqual(lag.iloc[48], 0.0)
        self.assertEqual(lag.iloc[95], 47.0)
        self.assertEqual(lag.iloc[96], 48.0)

    def test_origin_values_repeat_across_each_forecast_block(self) -> None:
        fuel = self.features["fuel_price_last"]
        self.assertTrue(fuel.iloc[:48].isna().all())
        self.assertTrue((fuel.iloc[48:96] == 1047.0).all())
        self.assertTrue((fuel.iloc[96:] == 1095.0).all())

    def test_recent_lmp_statistics_end_at_the_origin(self) -> None:
        mean = self.features["lmp_mean_last_24"]
        std = self.features["lmp_std_last_24"]
        expected_std = pd.Series(np.arange(24.0, 48.0)).std(ddof=1)
        self.assertTrue(mean.iloc[:48].isna().all())
        self.assertTrue((mean.iloc[48:96] == 35.5).all())
        self.assertTrue(np.allclose(std.iloc[48:96], expected_std))


if __name__ == "__main__":
    unittest.main()
