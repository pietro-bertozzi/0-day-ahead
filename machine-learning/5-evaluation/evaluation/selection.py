"""From runs to a decision: seeds -> configs, calibration filter, composite ranking, Pareto front,
simplicity rule, significance against the reference, and an optimism check of the selection itself.

  PYTHONPATH=4-modeling:5-evaluation uv run python -m evaluation.selection [--config NAME] [--season winter] [--top 15]

Reads the run files directly. Compares all runs in 4-modeling/predictions (or only those created by one config file, with --config NAME).
"""
import argparse

import numpy as np
import pandas as pd

from . import metrics as mt
from .evaluate import evaluate_runs
from .settings import ALPHA, COVERAGE_TOL, SIG_TOP, SIMPLICITY_TOL
from .significance import compare_to_reference, fold_losses

METRICS: list[str] = ["mae", "rmse", "winkler", "f1_extreme", "coverage"]
RANKED: dict[str, bool] = {"mae": True, "rmse": True, "winkler": True, "f1_extreme": False}  # metric: lower is better
SPEC_COLS: list[str] = ["dataset", "transform", "model", "params", "interval"]


def season_view(runs: pd.DataFrame, season: str) -> pd.DataFrame:
    """Runs with the metrics of the chosen season ('all' or 'winter') in the plain metric columns."""
    if season == "all":
        return runs
    out = runs.drop(columns=METRICS).copy()
    for m in METRICS:
        out[m] = runs[f"winter_{m}"]
    return out


def config_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Seeds -> configs: mean and spread over seeds of every metric, plus complexity."""
    g = runs.groupby("config_id")
    cfg = g[METRICS].mean()
    cfg = cfg.join(g[METRICS].std(ddof=0).add_suffix("_std"))
    cfg = cfg.join(g.agg(n_seeds=("run_id", "count"), n_features=("n_features", "first"),
                         seconds=("seconds", "mean"), **{c: (c, "first") for c in SPEC_COLS}))
    return cfg


def rank_configs(cfg: pd.DataFrame) -> pd.DataFrame:
    """Add `calibrated`, `composite` (mean normalised rank over the four challenge metrics, among
    calibrated configs; lower is better), `pareto` and `rank`."""
    cfg = cfg.copy()
    cfg["calibrated"] = (cfg["coverage"] - (1 - ALPHA)).abs() <= COVERAGE_TOL
    ok = cfg[cfg["calibrated"]]
    ranks = pd.DataFrame({m: ok[m].rank(ascending=asc) for m, asc in RANKED.items()})
    cfg["composite"] = (ranks.mean(axis=1) / max(len(ok), 1)).reindex(cfg.index)
    cfg["rank"] = cfg["composite"].rank(method="min")
    cfg["pareto"] = False
    if len(ok):
        loss = np.column_stack([ok[m].to_numpy() * (1 if asc else -1) for m, asc in RANKED.items()])
        front = np.array([not (np.all(loss <= row, axis=1) & np.any(loss < row, axis=1)).any() for row in loss])
        cfg.loc[ok.index, "pareto"] = front
    return cfg.sort_values("composite")


def choose(cfg: pd.DataFrame, tol: float = SIMPLICITY_TOL) -> tuple[str, str]:
    """(reference, chosen): the composite-best config, and the simplest config (fewest features, then
    fastest) that is within `tol` of it on both MAE and Winkler."""
    ok = cfg[cfg["calibrated"]]
    ref = ok["composite"].idxmin()
    r = ok.loc[ref]
    near = ok[(ok["mae"] <= r["mae"] * (1 + tol)) & (ok["winkler"] <= r["winkler"] * (1 + tol))]
    chosen = near.sort_values(["n_features", "seconds"]).index[0]
    return str(ref), str(chosen)


def optimism_check(per_fold: pd.DataFrame, runs: pd.DataFrame) -> dict[str, float | str]:
    """Select on the first half of the folds, then look at the same config on the second half.
    The gap between the two scores is the optimism of picking a winner among many configs."""
    cut = per_fold["fold"].max() // 2
    tables = {}
    for name, part in (("first", per_fold[per_fold["fold"] <= cut]), ("second", per_fold[per_fold["fold"] > cut])):
        res = runs[["run_id", "config_id", "n_features", "seconds", *SPEC_COLS]].merge(
            mt.pool(part, ["run_id"]), left_on="run_id", right_index=True)
        tables[name] = rank_configs(config_table(res))
    first, second = tables["first"], tables["second"]
    best = first.index[0]
    return {"selected_on_first_half": best,
            "mae_first_half": float(first.loc[best, "mae"]), "mae_second_half": float(second.loc[best, "mae"]),
            "winkler_first_half": float(first.loc[best, "winkler"]), "winkler_second_half": float(second.loc[best, "winkler"]),
            "rank_in_second_half": float(second.loc[best, "rank"]) if best in second.index else float("nan"),
            "n_configs": float(len(first))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None, help="only the runs created by this config file (its name without .json)")
    ap.add_argument("--season", default="all", choices=["all", "winter"])
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--tol", type=float, default=SIMPLICITY_TOL)
    ap.add_argument("--dm-metric", default="mae", choices=["mae", "rmse", "winkler"])
    a = ap.parse_args()

    runs, per_fold = evaluate_runs()
    if a.config is not None:
        runs = runs[runs["config"] == a.config]
        per_fold = per_fold[per_fold["run_id"].isin(runs["run_id"])]
    if a.season == "winter":
        per_fold = per_fold[per_fold["winter"]]
    cfg = rank_configs(config_table(season_view(runs, a.season)))

    ref, chosen = choose(cfg, a.tol)
    cols = ["dataset", "transform", "model", "interval", "n_features", "mae", "rmse", "winkler", "f1_extreme",
            "coverage", "composite", "pareto"]
    print(f"{len(cfg)} configs, {int(cfg['calibrated'].sum())} calibrated, {int(cfg['pareto'].sum())} on the Pareto front")
    print(cfg.head(a.top)[cols].to_string())
    print(f"\nreference (best composite): {ref}\nchosen (simplest within {a.tol:.0%} of it): {chosen}")

    losses = fold_losses(per_fold, runs, a.dm_metric)
    sig = compare_to_reference(losses, ref, [c for c in cfg.index[:SIG_TOP] if c in losses.columns])
    print(f"\nDiebold-Mariano vs reference ({a.dm_metric}, Holm-adjusted): "
          f"{int((~sig['distinguishable']).sum()) if len(sig) else 0} of the next {len(sig)} configs are not distinguishable from it")

    if a.season == "all":
        print("\noptimism check (select on first half of folds, re-score on second):")
        for k, v in optimism_check(per_fold, runs).items():
            print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
