"""One run = one combination (dataset, transform, model, params, interval, seed) evaluated on every
fold. Predictions are written to disk; metrics are computed later by evaluation.evaluate.

Output: 4-modeling/predictions/<run_id>.json, one file per run. The run id is a growing 6-digit number
(000000, 000001, ...), fixed by the "ids" of the config file that creates the run. The settings that define the
run are the first fields of the file.

File layout, in this order:
    {
      "run_id": ..., "config": ...,                                 <- id, name of the config file that created it
      "dataset": ..., "transform": ..., "model": ..., "params": [[key, value], ...],   <- the settings
      "interval": ..., "seed": ...,
      "n_features": ..., "n_folds": ..., "seconds": ...,            <- run info
      "predictions": {                                                                  <- the table
        "columns": ["fold", "t", "point", "lower", "upper"],
        "rows": [ [fold, t, point, lower, upper], ... ]                                 <- one row per line
      }
    }
fold  = forecast number (one forecast = 48 hours), t = hour index in train.csv (0 = first row),
point = forecast price, lower / upper = bounds of the 90% interval. Prices are rounded to 6 decimals.
A run that fails writes <run_id>.error.json (the settings and the error) instead.
"""
import json
import os
import time
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.data import n_hours
from evaluation.runs import read_header
from evaluation.settings import ALPHA, CALIB_HOURS, HORIZON, PREDICTIONS_DIR
from evaluation.validation import make_folds

from .datasets import get_dataset
from .models import REGISTRY, make_model
from .transforms import TRANSFORMS, make_transform

INTERVALS = ("conformal", "quantile", "cqr")


@dataclass(frozen=True)
class Spec:
    dataset: str
    transform: str
    model: str
    params: tuple = ()          # sorted (key, value) pairs, hashable
    interval: str = "conformal"
    seed: int = 0

    @property
    def params_dict(self) -> dict:
        return dict(self.params)


def is_valid(spec: Spec, columns: Iterable[str]) -> bool:
    cls = REGISTRY[spec.model]
    if spec.interval in ("quantile", "cqr") and not cls.quantile:
        return False
    if cls.raw_target and spec.transform != "identity":
        return False
    return set(cls.requires(spec.params_dict)) <= set(columns)


GRID_KEYS: tuple[str, ...] = ("ids", "dataset", "transform", "model", "interval", "seed")


def load_grid(path: Path) -> dict:
    """Read and check a grid config. The file is JSON, with the same names as the output files:

        {
          "ids":       [4, 7],                             this config produces runs 4 to 7 (inclusive), in expansion order
          "dataset":   ["raw", "features_v1"],            file names in data/3-data-preparation/preprocessed/ (or "raw")
          "transform": ["identity", "asinh", "log"],
          "model": {                                       model name -> hyperparameter name -> values to try
            "lightgbm": {"n_estimators": [200, 500], "num_leaves": [15, 63]},
            "ridge":    {"alpha": [0.1, 1.0]}              {} means the model's defaults
          },
          "interval":  ["conformal", "quantile", "cqr"],
          "seed":      [0, 1, 2]
        }

    Every list is fully crossed with every other. Combinations that cannot work are dropped (see is_valid).
    The config file can have any name (baseline.json, raw_all.json, ...). Its "ids" must cover exactly the
    runs it expands to, so the id of every run is fixed by the config; the same id names the run's predictions
    and metrics files.
    """
    grid = json.loads(Path(path).read_text())
    missing, extra = set(GRID_KEYS) - set(grid), set(grid) - set(GRID_KEYS)
    if missing or extra:
        raise ValueError(f"config {path}: missing keys {sorted(missing)}, unknown keys {sorted(extra)}; expected {list(GRID_KEYS)}")
    for key, known in (("model", REGISTRY), ("transform", TRANSFORMS), ("interval", INTERVALS)):
        unknown = [v for v in grid[key] if v not in known]
        if unknown:
            raise ValueError(f"config {path}: unknown {key} {unknown}; known: {sorted(known)}")
    ids = grid["ids"]
    if not (isinstance(ids, list) and len(ids) == 2 and all(isinstance(i, int) for i in ids) and 0 <= ids[0] <= ids[1]):
        raise ValueError(f"config {path}: \"ids\" must be [first, last] with 0 <= first <= last, got {ids}")
    return grid


def expand(grid: dict) -> list[Spec]:
    """Full factorial expansion of a grid config, dropping incompatible combinations."""
    specs = []
    for dataset in grid["dataset"]:
        columns = get_dataset(dataset)[0].columns
        for tf, (model, space), interval in product(grid["transform"], grid["model"].items(), grid["interval"]):
            keys = sorted(space)
            seeds = grid["seed"] if REGISTRY[model].stochastic else grid["seed"][:1]
            for values in product(*(space[k] for k in keys)):
                params = tuple(zip(keys, values))
                for seed in seeds:
                    s = Spec(dataset, tf, model, params, interval, seed)
                    if is_valid(s, columns):
                        specs.append(s)
    return specs


def forecast(spec: Spec, X_tr: pd.DataFrame, y_tr: np.ndarray, X_te: pd.DataFrame,
             history: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit on a training window, return (point, lower, upper) in price units. `history` = the prices before the
    origin, for models that read them (the seasonal-naive baseline)."""
    tf = make_transform(spec.transform).fit(y_tr)
    z = tf.forward(y_tr)
    p = spec.params_dict
    a = ALPHA
    if spec.interval == "conformal":
        n = CALIB_HOURS
        m = make_model(spec.model, p, spec.seed, history).fit(X_tr.iloc[:-n], z[:-n])
        res = y_tr[-n:] - tf.inverse(m.predict(X_tr.iloc[-n:]))
        q_lo, q_hi = np.quantile(res, [a / 2, 1 - a / 2])
        m = make_model(spec.model, p, spec.seed, history).fit(X_tr, z)
        point = tf.inverse(m.predict(X_te))
        lo, hi = point + q_lo, point + q_hi
    elif spec.interval == "quantile":
        m = make_model(spec.model, p, spec.seed, history).fit(X_tr, z)
        m.fit_quantiles(X_tr, z, a / 2, 1 - a / 2)
        point = tf.inverse(m.predict(X_te))
        lo, hi = (tf.inverse(v) for v in m.predict_quantiles(X_te))
    elif spec.interval == "cqr":
        # quantile bounds, then widened (or narrowed) by the amount they missed on the last 28 days
        n = CALIB_HOURS
        m = make_model(spec.model, p, spec.seed, history).fit_quantiles(X_tr.iloc[:-n], z[:-n], a / 2, 1 - a / 2)
        lo_c, hi_c = (tf.inverse(v) for v in m.predict_quantiles(X_tr.iloc[-n:]))
        miss = np.maximum(lo_c - y_tr[-n:], y_tr[-n:] - hi_c)       # > 0 when the price fell outside the bounds
        shift = np.quantile(miss, min(1.0, (1 - a) * (1 + 1 / n)))
        m = make_model(spec.model, p, spec.seed, history).fit(X_tr, z)
        m.fit_quantiles(X_tr, z, a / 2, 1 - a / 2)
        point = tf.inverse(m.predict(X_te))
        lo, hi = (tf.inverse(v) for v in m.predict_quantiles(X_te))
        lo, hi = lo - shift, hi + shift
    else:
        raise ValueError(spec.interval)
    return point, np.minimum(lo, point), np.maximum(hi, point)


def spec_from_header(h: dict) -> Spec:
    return Spec(h["dataset"], h["transform"], h["model"], tuple(tuple(kv) for kv in h["params"]), h["interval"], h["seed"])


def assign_ids(specs: list[Spec], ids: list[int]) -> dict[Spec, str]:
    """The id of each spec, fixed by the config: the specs, in expansion order, get ids first..last.
    The number of runs must match the range, and an id already used by a run with other settings is refused."""
    first, last = ids
    if len(specs) != last - first + 1:
        raise ValueError(f"the config expands to {len(specs)} runs but its ids [{first}, {last}] cover {last - first + 1}; "
                         f"set \"ids\" to [{first}, {first + len(specs) - 1}]")
    out: dict[Spec, str] = {}
    for i, s in enumerate(specs):
        run_id = f"{first + i:06d}"
        for suffix in (".json", ".error.json"):
            p = PREDICTIONS_DIR / f"{run_id}{suffix}"
            if p.exists() and spec_from_header(read_header(p)) != s:
                raise ValueError(f"id {run_id} is already used by a run with other settings ({p.name}); choose other ids")
        out[s] = run_id
    return out


def is_done(run_id: str) -> bool:
    return (PREDICTIONS_DIR / f"{run_id}.json").exists() or (PREDICTIONS_DIR / f"{run_id}.error.json").exists()


def _atomic_write(path: Path, writer: Callable[[Path], object]) -> None:
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    writer(tmp)
    os.replace(tmp, path)


def _run_json(meta: dict, preds: pd.DataFrame) -> str:
    """The general fields first (indented), then the table: a header and one row per line, like a CSV."""
    head = json.dumps(meta, indent=2, default=str)[:-2]            # drop the closing "\n}"
    cols = ["fold", "t", "point", "lower", "upper"]
    cols_json = json.dumps(cols)
    values = [preds[c].round(6).tolist() if c in ("point", "lower", "upper") else preds[c].tolist() for c in cols]
    body = ",\n".join("      " + json.dumps(list(r)) for r in zip(*values))
    return f'{head},\n  "predictions": {{\n    "columns": {cols_json},\n    "rows": [\n{body}\n    ]\n  }}\n}}\n'


def run(spec: Spec, run_id: str, config: str) -> dict:
    """Execute every validation fold; write one <run_id>.json: the spec and run info, then the predictions as a table."""
    X, y = get_dataset(spec.dataset)
    d = PREDICTIONS_DIR
    d.mkdir(parents=True, exist_ok=True)
    rows, t0 = [], time.perf_counter()
    try:
        for fold in make_folds(n_hours()):
            tr = X.iloc[:fold.origin]
            ok = tr.notna().all(axis=1).to_numpy()          # drop warm-up rows with undefined lags
            te = X.iloc[fold.origin:fold.origin + HORIZON]
            point, lo, hi = forecast(spec, tr[ok], y[:fold.origin][ok], te, y[:fold.origin])
            rows.append(pd.DataFrame({"fold": fold.index, "t": np.arange(fold.origin, fold.origin + HORIZON),
                                      "point": point, "lower": lo, "upper": hi}))
    except Exception as e:  # keep the grid going; failures are recorded, not retried unless asked
        _atomic_write(d / f"{run_id}.error.json",
                      lambda p: p.write_text(json.dumps({"run_id": run_id, "config": config, **asdict(spec),
                                                         "error": repr(e)}, default=str)))
        return {"run_id": run_id, "error": repr(e)}
    meta = {"run_id": run_id, "config": config, **asdict(spec), "n_features": X.shape[1] if REGISTRY[spec.model].uses_features else 0,
            "n_folds": len(rows), "seconds": round(time.perf_counter() - t0, 2)}
    _atomic_write(d / f"{run_id}.json", lambda p: p.write_text(_run_json(meta, pd.concat(rows))))
    return meta

