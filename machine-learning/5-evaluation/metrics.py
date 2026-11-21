"""Competition metrics: MAE, RMSE, extreme-hour F1, Winkler score (+ coverage).

All functions work on a predictions table (see backtest.py) with columns
``t`` (hour index of the full series), ``y`` (actual), ``point``, ``lower``, ``upper``.
"""
import numpy as np
import pandas as pd

ALPHA = 0.1          # 90% prediction interval
EXTREME_WINDOW = 168  # hours before each hour used for the 5th/95th percentiles


def mae(y, pred):
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(pred))))


def rmse(y, pred):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(pred)) ** 2)))


def winkler(y, lower, upper, alpha=ALPHA):
    """Mean Winkler score: width + (2/alpha) * distance outside the interval. Lower is better."""
    y, lower, upper = map(np.asarray, (y, lower, upper))
    score = upper - lower
    score = score + (2 / alpha) * np.where(y < lower, lower - y, 0.0)
    score = score + (2 / alpha) * np.where(y > upper, y - upper, 0.0)
    return float(np.mean(score))


def coverage(y, lower, upper):
    y, lower, upper = map(np.asarray, (y, lower, upper))
    return float(np.mean((y >= lower) & (y <= upper)))


def extreme_thresholds(series, t, window=EXTREME_WINDOW):
    """5th and 95th percentile of the ``window`` actual prices before each hour index in ``t``.

    ``series`` is the full actual price array indexed by hour index; hours without
    a full window of history get NaN.
    """
    series = np.asarray(series, dtype=float)
    lo = np.full(len(t), np.nan)
    hi = np.full(len(t), np.nan)
    for i, ti in enumerate(t):
        if ti >= window:
            w = series[ti - window:ti]
            lo[i], hi[i] = np.percentile(w, [5, 95])
    return lo, hi


def extreme_f1(pred_table, actual_series, window=EXTREME_WINDOW):
    """F1 for extreme-price hours.

    An hour is extreme if the price is > 95th or < 5th percentile of the previous
    ``window`` actual hours. The forecast is labelled with the same thresholds
    applied to the point forecast. Returns F1 for both tails pooled, and for each tail.
    """
    t = pred_table["t"].to_numpy()
    lo, hi = extreme_thresholds(actual_series, t, window)
    ok = ~np.isnan(lo)
    y = pred_table["y"].to_numpy()[ok]
    p = pred_table["point"].to_numpy()[ok]
    lo, hi = lo[ok], hi[ok]

    def f1(true, pred):
        tp = np.sum(true & pred)
        fp = np.sum(~true & pred)
        fn = np.sum(true & ~pred)
        denom = 2 * tp + fp + fn
        return float(2 * tp / denom) if denom else float("nan")

    ya_hi, ya_lo = y > hi, y < lo
    pa_hi, pa_lo = p > hi, p < lo
    return {
        "f1_extreme": f1(ya_hi | ya_lo, pa_hi | pa_lo),
        "f1_high": f1(ya_hi, pa_hi),
        "f1_low": f1(ya_lo, pa_lo),
        "n_extreme_actual": int(np.sum(ya_hi | ya_lo)),
    }


def evaluate(pred_table, actual_series):
    """All metrics on a pooled predictions table."""
    y = pred_table["y"]
    out = {
        "mae": mae(y, pred_table["point"]),
        "rmse": rmse(y, pred_table["point"]),
        "winkler": winkler(y, pred_table["lower"], pred_table["upper"]),
        "coverage": coverage(y, pred_table["lower"], pred_table["upper"]),
    }
    out.update(extreme_f1(pred_table, actual_series))
    return out
