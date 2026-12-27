"""Challenge metrics, computed from saved predictions (never during training).

 - MAE, RMSE on the point forecast.
 - Winkler score of the 90% interval (lower is better), and coverage / width as diagnostics.
 - F1 on extreme-price hours: an hour is extreme if its price is above the 95th or below the 5th
   percentile of the actual prices of the preceding week. A forecast hour is flagged extreme by
   applying the same thresholds to the forecast value. The rules do not say whether the two tails
   are one class: `f1_extreme` pools them (a flag in the wrong tail still counts as a hit);
   `f1_upper` / `f1_lower` score each tail separately.

Everything is built from additive per-hour statistics (STAT_COLS), so metrics of any subset of
hours, folds or runs can be recomputed by summing the statistics and calling `from_stats`.

How the grouping works ("add up first, divide at the end"):
  hour_stats -> one row per hour with sums-to-be: absolute error, squared error, Winkler penalty,
                inside-the-interval flag, and extreme-hour hits / false alarms / misses.
  groupby(...).sum() -> adds the rows of any group together (a fold, a run, winter folds, an hour of day...).
  from_stats -> turns the summed statistics into metrics (MAE = total abs error / hours, F1 = 2TP / (2TP+FP+FN), ...).
Averaging per-fold metrics instead would be wrong for F1: a fold with 0-1 extreme hours has an unstable F1.
For MAE and coverage both ways agree, since every fold has exactly 48 hours.
"""
import numpy as np
import pandas as pd

from .settings import ALPHA, EXTREME_Q, EXTREME_WINDOW

STAT_COLS: list[str] = ["n", "abs_err", "sq_err", "winkler", "covered", "width",
                        "ext_tp", "ext_fp", "ext_fn", "up_tp", "up_fp", "up_fn", "lo_tp", "lo_fp", "lo_fn"]


def mae(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean(np.abs(y - p)))


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - p) ** 2)))


def winkler(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = ALPHA) -> float:
    pen = (2 / alpha) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0))
    return float(np.mean(hi - lo + pen))


def extreme_thresholds(price: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per hour t: (q05, q95) of the actual prices in hours [t-168, t-1]. NaN for the first week."""
    s = pd.Series(price)
    past = s.shift(1).rolling(EXTREME_WINDOW)
    return past.quantile(EXTREME_Q).to_numpy(), past.quantile(1 - EXTREME_Q).to_numpy()


def hour_stats(y: np.ndarray, p: np.ndarray, lo: np.ndarray, hi: np.ndarray,
               q_lo: np.ndarray, q_hi: np.ndarray) -> pd.DataFrame:
    """One row per hour with the additive statistics of STAT_COLS."""
    t_up, t_lo, p_up, p_lo = y > q_hi, y < q_lo, p > q_hi, p < q_lo
    out: dict[str, np.ndarray] = {
        "n": np.ones(len(y)), "abs_err": np.abs(y - p), "sq_err": (y - p) ** 2,
        "winkler": (hi - lo) + (2 / ALPHA) * (np.maximum(lo - y, 0) + np.maximum(y - hi, 0)),
        "covered": ((y >= lo) & (y <= hi)).astype(float), "width": hi - lo,
    }
    for prefix, t, q in (("ext", t_up | t_lo, p_up | p_lo), ("up", t_up, p_up), ("lo", t_lo, p_lo)):
        out[f"{prefix}_tp"], out[f"{prefix}_fp"], out[f"{prefix}_fn"] = t & q, ~t & q, t & ~q
    return pd.DataFrame(out).astype(float)


def _div(a: pd.Series, b: pd.Series) -> pd.Series:
    return (a / b.where(b > 0)).fillna(0.0)


def _f1(tp: pd.Series, fp: pd.Series, fn: pd.Series) -> pd.Series:
    return _div(2 * tp, 2 * tp + fp + fn)


def from_stats(s: pd.DataFrame) -> pd.DataFrame:
    """Metrics from summed statistics (one row per group)."""
    out = pd.DataFrame(index=s.index)
    out["mae"] = s["abs_err"] / s["n"]
    out["rmse"] = np.sqrt(s["sq_err"] / s["n"])
    out["winkler"] = s["winkler"] / s["n"]
    out["coverage"] = s["covered"] / s["n"]
    out["width"] = s["width"] / s["n"]
    out["f1_extreme"] = _f1(s["ext_tp"], s["ext_fp"], s["ext_fn"])
    out["precision_extreme"] = _div(s["ext_tp"], s["ext_tp"] + s["ext_fp"])
    out["recall_extreme"] = _div(s["ext_tp"], s["ext_tp"] + s["ext_fn"])
    out["f1_upper"] = _f1(s["up_tp"], s["up_fp"], s["up_fn"])
    out["f1_lower"] = _f1(s["lo_tp"], s["lo_fp"], s["lo_fn"])
    return out


def pool(stats: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Sum the statistics within each group, then compute the metrics."""
    return from_stats(stats.groupby(by)[STAT_COLS].sum())


def score(y: np.ndarray, p: np.ndarray, lo: np.ndarray, hi: np.ndarray,
          q_lo: np.ndarray, q_hi: np.ndarray) -> dict[str, float]:
    total = hour_stats(y, p, lo, hi, q_lo, q_hi).sum().to_frame().T
    return {k: float(v) for k, v in from_stats(total).iloc[0].items()}
