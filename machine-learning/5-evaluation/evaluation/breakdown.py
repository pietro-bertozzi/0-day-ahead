"""Where does a model fail? Metrics of a run split by forecast day, hour of day and fold.
Used by evaluate.py to fill the "breakdown" part of each run's metrics file."""
import pandas as pd

from . import metrics as mt
from .data import load_raw
from .runs import read_run
from .settings import PREDICTIONS_DIR


def breakdown(run_id: str) -> pd.DataFrame:
    raw = load_raw()
    q_lo, q_hi = mt.extreme_thresholds(raw["lmp"].to_numpy())
    _, df = read_run(PREDICTIONS_DIR / f"{run_id}.json")
    t = df["t"].to_numpy()
    hs = mt.hour_stats(raw["lmp"].to_numpy()[t], df["point"].to_numpy(), df["lower"].to_numpy(),
                       df["upper"].to_numpy(), q_lo[t], q_hi[t])
    origin = df.groupby("fold")["t"].transform("min").to_numpy()
    hs["forecast_day"] = (t - origin) // 24 + 1
    hs["hour_of_day"] = raw["hour"].to_numpy()[t]
    hs["fold"] = df["fold"].to_numpy()
    parts = []
    for by in ("forecast_day", "hour_of_day", "fold"):
        m = mt.pool(hs, [by]).reset_index().rename(columns={by: "level"})
        m.insert(0, "split", by)
        parts.append(m)
    out = pd.concat(parts, ignore_index=True)
    out.insert(0, "run_id", run_id)
    return out
