"""Diebold-Mariano comparison of forecast accuracy on per-fold losses.

Folds are non-overlapping 48-hour forecasts, so the per-fold loss differences are treated as a sample
(one-step DM with the Harvey small-sample t reference). Many configs are compared with the reference,
so p-values are Holm-adjusted.
"""
import numpy as np
import pandas as pd
from scipy import stats

from .settings import SIG_LEVEL

LOSS_COL: dict[str, tuple[str, str]] = {"mae": ("abs_err", "n"), "rmse": ("sq_err", "n"), "winkler": ("winkler", "n")}


def dm_test(loss_a: np.ndarray, loss_b: np.ndarray) -> tuple[float, float]:
    """(statistic, two-sided p-value) for H0: equal expected loss. Positive statistic: a is worse than b."""
    d = np.asarray(loss_a, dtype=float) - np.asarray(loss_b, dtype=float)
    k = len(d)
    sd = d.std(ddof=1)
    if k < 3 or sd == 0:
        return 0.0, 1.0
    t = d.mean() / (sd / np.sqrt(k))
    return float(t), float(2 * stats.t.sf(abs(t), k - 1))


def holm(p: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def fold_losses(per_fold: pd.DataFrame, runs: pd.DataFrame, metric: str = "mae") -> pd.DataFrame:
    """Loss per fold (rows) and config (columns), averaged over seeds."""
    num, den = LOSS_COL[metric]
    df = per_fold.merge(runs[["run_id", "config_id"]], on="run_id")
    df["loss"] = df[num] / df[den]
    return df.groupby(["fold", "config_id"])["loss"].mean().unstack("config_id")


def compare_to_reference(losses: pd.DataFrame, reference: str, candidates: list[str]) -> pd.DataFrame:
    """DM test of each candidate against the reference on the folds both have."""
    rows = []
    for c in candidates:
        if c == reference:
            continue
        pair = losses[[c, reference]].dropna()
        stat, p = dm_test(pair[c].to_numpy(), pair[reference].to_numpy())
        rows.append({"config_id": c, "mean_loss_diff": float((pair[c] - pair[reference]).mean()),
                     "dm_stat": stat, "p_value": p})
    out = pd.DataFrame(rows)
    if len(out):
        out["p_holm"] = holm(out["p_value"].to_numpy())
        out["distinguishable"] = out["p_holm"] < SIG_LEVEL
    return out
