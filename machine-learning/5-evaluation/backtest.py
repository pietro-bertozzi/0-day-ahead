"""Rolling-origin backtest on train.csv.

Origins are weekly. Each fold forecasts 48 hours starting Wednesday 00:00 (as in the
sample submission), i.e. the origin is Tuesday 23:00. For each origin the model is trained
with an expanding window and with a sliding window of 52 weeks.

A forecaster is a function ``f(train, test_inputs) -> DataFrame`` with columns
``point``, ``lower``, ``upper`` (48 rows, same order as ``test_inputs``).
``train`` holds all columns up to the origin; ``test_inputs`` only holds the
columns available at forecast time (no ``lmp``, no ``fuel_price``).
"""
from pathlib import Path

import numpy as np
import pandas as pd

from metrics import evaluate

DATA = Path(__file__).resolve().parents[2] / "challenge-data" / "train.csv"
HORIZON = 48
WEEK = 168
SLIDING_WEEKS = 52
FIRST_TEST_WEEK = 53          # first fold forecasts Wednesday of this week
TEST_WEEKDAY = 4              # Wednesday (1 = Sunday)
TEST_INPUT_COLS = ["week", "weekday", "hour", "load_local", "load_system", "solar_local", "solar_system"]


def load_train(path=DATA):
    df = pd.read_csv(path)
    df["t"] = ((df["week"] - 1) * 7 + (df["weekday"] - 1)) * 24 + df["hour"]
    df = df.sort_values("t").reset_index(drop=True)
    # the "168 hours before" logic relies on a regular hourly index
    assert df["t"].is_unique, "duplicate hours"
    assert (df["t"].diff().dropna() == 1).all(), "gaps in the hourly index"
    assert df["t"].iloc[0] == 0
    return df


def origins(df):
    """Row index where each test period starts (Wednesday 00:00, weekly)."""
    starts = df.index[(df["weekday"] == TEST_WEEKDAY) & (df["hour"] == 0) & (df["week"] >= FIRST_TEST_WEEK)]
    return [s for s in starts if s + HORIZON <= len(df)]


def train_slice(df, start, window):
    if window == "expanding":
        return df.iloc[:start]
    if window == "sliding":
        return df.iloc[max(0, start - SLIDING_WEEKS * WEEK):start]
    raise ValueError(window)


def run_backtest(df, forecaster, windows=("expanding", "sliding")):
    """Returns the pooled predictions table (one row per fold, window and hour)."""
    rows = []
    for window in windows:
        for fold, start in enumerate(origins(df)):
            train = train_slice(df, start, window)
            test = df.iloc[start:start + HORIZON]
            fc = forecaster(train.copy(), test[TEST_INPUT_COLS].copy())
            assert len(fc) == HORIZON and {"point", "lower", "upper"} <= set(fc.columns)
            out = pd.DataFrame({
                "window": window,
                "fold": fold,
                "t": test["t"].to_numpy(),
                "y": test["lmp"].to_numpy(),
                "point": fc["point"].to_numpy(),
                "lower": fc["lower"].to_numpy(),
                "upper": fc["upper"].to_numpy(),
            })
            rows.append(out)
    return pd.concat(rows, ignore_index=True)


def summarize(pred_table, df):
    """Pooled metrics per window, plus per-fold MAE for variability."""
    actual = df["lmp"].to_numpy()
    res = {w: evaluate(g, actual) for w, g in pred_table.groupby("window")}
    return pd.DataFrame(res).T


def per_fold_mae(pred_table):
    g = pred_table.assign(ae=(pred_table["y"] - pred_table["point"]).abs())
    return g.groupby(["window", "fold"])["ae"].mean().unstack(0)
