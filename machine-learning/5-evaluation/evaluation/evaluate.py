"""Turn saved predictions into metrics. Writes one file per run, named like its predictions file:

  5-evaluation/metrics/<run_id>.json   general fields, then metrics blocks (all / winter / other folds, forecast days, hours of day)

File layout, in this order (the file name is the same run id as the predictions file):
    {
      "run_id": ..., "config": ..., "dataset": ..., "transform": ..., "model": ..., "params": [...],
      "interval": ..., "seed": ..., "n_features": ..., "n_folds": ..., "seconds": ...,   <- as in the predictions file
      "vs_baseline": {"baseline": "000000", "mae": {baseline, run, improvement_pct}, ...},  <- mae, rmse, winkler, f1_extreme
                                                    all folds; improvement_pct > 0 = better than the baseline
      "metrics": {
        "all_folds":      {mae, rmse, winkler, coverage, width, f1_extreme, precision_extreme,
                           recall_extreme, f1_upper, f1_lower},                         <- every forecast
        "winter_folds":   {same metrics},                                               <- winter forecasts only
        "other_folds":    {same metrics},                                               <- all the others
        "forecast_day_1": {same metrics},  "forecast_day_2": {same metrics},            <- hours 1-24 / 25-48 of each forecast
        "hour_of_day_0": {same metrics}, ... "hour_of_day_23": {same metrics}           <- hour of the day being predicted
      }
    }
Each block pools all its hours (see metrics.py). Values are rounded to 4 decimals; null = no such hours.
Winter = week of year 0-8 or 48-51 (see settings.is_winter). Metric definitions: see metrics.py.

The per-fold statistics (needed by selection and the significance tests) are not stored: they are
recomputed from the run files whenever needed (`evaluate_runs`).

  PYTHONPATH=4-modeling:5-evaluation uv run python -m evaluation.evaluate
"""
import json

import numpy as np
import pandas as pd

from . import metrics as mt
from .data import load_raw
from .runs import list_runs, read_run
from .breakdown import breakdown
from .settings import BASELINE_ID, METRICS_DIR, is_winter

SPEC_COLS: list[str] = ["dataset", "transform", "model", "params", "interval"]


def config_id(meta: pd.DataFrame) -> pd.Series:
    return meta[SPEC_COLS].astype(str).agg("|".join, axis=1)


def evaluate_runs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (runs, per_fold): run-level results and per-fold additive statistics."""
    y_all = load_raw()["lmp"].to_numpy()
    q_lo, q_hi = mt.extreme_thresholds(y_all)
    metas: list[dict] = []
    folds: list[pd.DataFrame] = []
    for path in list_runs():
        meta, df = read_run(path)
        t = df["t"].to_numpy()
        hs = mt.hour_stats(y_all[t], df["point"].to_numpy(), df["lower"].to_numpy(), df["upper"].to_numpy(),
                           q_lo[t], q_hi[t])
        hs["fold"] = df["fold"].to_numpy()
        per = hs.groupby("fold").sum()
        per["origin"] = df.groupby("fold")["t"].min()
        per["run_id"] = meta["run_id"]
        folds.append(per.reset_index())
        metas.append({**meta, "params": json.dumps(meta["params"])})
    if not metas:
        return pd.DataFrame(), pd.DataFrame()
    per_fold = pd.concat(folds, ignore_index=True)
    per_fold["winter"] = is_winter(per_fold["origin"].to_numpy())
    runs = pd.DataFrame(metas)
    runs["config_id"] = config_id(runs)
    overall = mt.pool(per_fold, ["run_id"])
    winter = mt.pool(per_fold[per_fold["winter"]], ["run_id"]).add_prefix("winter_")
    other = mt.pool(per_fold[~per_fold["winter"]], ["run_id"]).add_prefix("other_")
    runs = runs.merge(overall, left_on="run_id", right_index=True)
    runs = runs.merge(winter, left_on="run_id", right_index=True, how="left").merge(other, left_on="run_id", right_index=True, how="left")
    return runs, per_fold


GENERAL: list[str] = ["run_id", "config", "dataset", "transform", "model", "params", "interval", "seed",
                      "n_features", "n_folds", "seconds"]
METRIC_NAMES: list[str] = ["mae", "rmse", "winkler", "coverage", "width", "f1_extreme", "precision_extreme",
                           "recall_extreme", "f1_upper", "f1_lower"]


def _clean(v: object) -> object:
    """Plain, rounded JSON value (NaN -> null)."""
    if isinstance(v, (float, np.floating)):
        return None if np.isnan(v) else round(float(v), 4)
    return v.item() if isinstance(v, np.generic) else v


COMPARED: dict[str, bool] = {"mae": True, "rmse": True, "winkler": True, "f1_extreme": False}   # metric: lower is better


def vs_baseline(row: pd.Series, base: pd.Series) -> dict:
    """Improvement over the baseline run, in % (positive = better than the baseline), on all folds."""
    out: dict = {"baseline": BASELINE_ID}
    for m, lower_better in COMPARED.items():
        b, r = float(base[m]), float(row[m])
        out[m] = {"baseline": _clean(b), "run": _clean(r),
                  "improvement_pct": _clean(100 * ((b - r) if lower_better else (r - b)) / abs(b)) if b else None}
    return out


def run_report(row: pd.Series, base: pd.Series | None = None) -> dict:
    """The metrics file of one run: general fields, then one block of metrics per slice (all / winter / other
    folds, forecast day 1-2, hour of day 0-23)."""
    out: dict = {k: _clean(row[k]) for k in GENERAL}
    out["params"] = json.loads(row["params"])
    if base is not None:
        out["vs_baseline"] = vs_baseline(row, base)
    out["metrics"] = {"all_folds": {m: _clean(row[m]) for m in METRIC_NAMES},
                      "winter_folds": {m: _clean(row[f"winter_{m}"]) for m in METRIC_NAMES},
                      "other_folds": {m: _clean(row[f"other_{m}"]) for m in METRIC_NAMES}}
    bd = breakdown(row["run_id"])
    for _, r in bd[bd["split"].isin(["forecast_day", "hour_of_day"])].iterrows():
        out["metrics"][f"{r['split']}_{r['level']}"] = {m: _clean(r[m]) for m in METRIC_NAMES}
    return out


def main() -> None:
    runs, _ = evaluate_runs()
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    base_rows = runs[runs["run_id"] == BASELINE_ID]
    base = base_rows.iloc[0] if len(base_rows) else None
    if base is None or base["model"] != "seasonal_naive":
        print(f"WARNING: run {BASELINE_ID} is not the baseline; run 4-modeling/configs/{BASELINE_ID}.json first")
        base = None
    for _, row in runs.iterrows():
        (METRICS_DIR / f"{row['run_id']}.json").write_text(json.dumps(run_report(row, base), indent=2) + "\n")
    print(f"{len(runs)} runs evaluated -> {METRICS_DIR}")


if __name__ == "__main__":
    main()
