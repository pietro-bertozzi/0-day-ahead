"""Datasets come ready-made from the data phase: data/3-data-preparation/preprocessed/<name>.parquet.

This module only loads them; it builds no features. A dataset name is the parquet file name without
the extension. The file needs the same rows as train.csv, in the same order, with the columns
week, weekday, hour and lmp; every other column is a feature.

One built-in dataset needs no file: 'raw' = train.csv exactly as given, no engineering: hour, weekday, the four
load and solar columns and fuel_price. 'week' is left out (a running counter). Caveat: fuel_price is not
available in the test period, so scores on 'raw' are somewhat optimistic.

Leakage rule (the data phase must respect it): a feature on row t may use price or fuel only from
hours <= t - MIN_LAG (48), so it is known at forecast time for every hour of the 48-hour horizon.
Load and solar are forecasts known for the horizon, so their values at hour t itself are allowed.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from evaluation.data import load_raw
from evaluation.settings import MIN_LAG, PREPROCESSED_DIR


PRICE_LAGS = (48, 72, 168)      # hours; every lag must be >= MIN_LAG so it is known for the whole 48-hour horizon


@lru_cache(maxsize=64)
def get_dataset(name: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Return (X, y): feature DataFrame and price array, both indexed by hour t.

    A name can carry modifiers after '+': 'subset_092+lags' = that subset plus the price lags lmp_lag48,
    lmp_lag72 and lmp_lag168 (row t holds the price of hour t - lag, NaN at the start; the runner drops those rows).
    """
    base, *mods = name.split("+")
    X, y = _load_base(base)
    for mod in mods:
        if mod != "lags":
            raise ValueError(f"unknown dataset modifier '{mod}' in '{name}'")
        assert min(PRICE_LAGS) >= MIN_LAG
        X = X.assign(**{f"lmp_lag{k}": pd.Series(y).shift(k).to_numpy() for k in PRICE_LAGS})
    return X, y


def _load_base(name: str) -> tuple[pd.DataFrame, np.ndarray]:
    raw = load_raw()
    if name.startswith("subset_"):
        # feature subsets from the data phase: preprocessed/features/subset_NNN.csv, selected columns then lmp last.
        # Here week, weekday and hour are features when the subset contains them.
        df = pd.read_csv(PREPROCESSED_DIR / "features" / f"{name}.csv")
        if len(df) != len(raw) or not np.array_equal(df["lmp"].to_numpy(), raw["lmp"].to_numpy()):
            raise ValueError(f"dataset '{name}' does not match train.csv (rows or lmp)")
        return df.drop(columns=["lmp"]).astype(float), raw["lmp"].to_numpy(dtype=float)
    if name == "raw":
        return raw.drop(columns=["week", "lmp"]).astype(float), raw["lmp"].to_numpy(dtype=float)
    df = pd.read_parquet(PREPROCESSED_DIR / f"{name}.parquet").reset_index(drop=True)
    if len(df) != len(raw):
        raise ValueError(f"dataset '{name}' must have the same rows as train.csv ({len(raw)}), has {len(df)}")
    X = df.drop(columns=["week", "weekday", "hour", "lmp"]).astype(float)
    return X, raw["lmp"].to_numpy(dtype=float)
