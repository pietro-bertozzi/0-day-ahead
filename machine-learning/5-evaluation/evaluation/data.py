"""Loading the challenge data. Row index t is the hour number since the start of the series."""
from functools import lru_cache

import numpy as np
import pandas as pd

from .settings import TRAIN_CSV


@lru_cache(maxsize=1)
def load_raw() -> pd.DataFrame:
    df = pd.read_csv(TRAIN_CSV)
    t = ((df["week"] - 1) * 7 + (df["weekday"] - 1)) * 24 + df["hour"]
    assert (t.to_numpy() == np.arange(len(df))).all(), "train.csv must be a gap-free hourly series"
    assert not df.isna().any().any(), "train.csv contains missing values"
    return df


def n_hours() -> int:
    return len(load_raw())
