"""Fixed constants. The validation scheme is the ruler: it is defined here once and never searched over."""
from pathlib import Path

import numpy as np

ML_DIR = Path(__file__).resolve().parents[2]          # machine-learning/
ROOT = ML_DIR.parent
TRAIN_CSV = ROOT / "challenge-data" / "train.csv"
PREPROCESSED_DIR = ROOT / "data" / "3-data-preparation" / "preprocessed"
PREDICTIONS_DIR = ML_DIR / "4-modeling" / "predictions"
METRICS_DIR = ML_DIR / "5-evaluation" / "metrics"

# Forecast task: the model runs at the start of a day with data up to the previous hour and
# forecasts the next 48 hours.
HORIZON = 48
ALPHA = 0.10                      # 90% prediction interval
MIN_LAG = HORIZON                 # price/fuel lags below this would not be known at forecast time

# Validation scheme (simple): expanding window, one forecast every 48 hours so that the forecasts tile
# the validation period with no gap and no overlap (origins cycle through all weekdays), first origin
# after 52 weeks of history, last forecast ends within 48 hours of the end of the data.
MIN_TRAIN_HOURS = 52 * 168
ORIGIN_STEP = HORIZON

# Every run has a 6-digit id (000000, 000001, ...) fixed by the "ids" range in the config file that creates it. The same id
# names the run's predictions file (4-modeling/predictions/<id>.json) and its metrics file (5-evaluation/metrics/<id>.json).
# Run 000000 is the baseline every run is compared with: seasonal naive, "same hour last week", conformal interval
# (4-modeling/configs/baseline.json). evaluate.py adds a "vs_baseline" block to every metrics file.
BASELINE_ID = "000000"

# Conformal interval: residuals measured on the last CALIB_HOURS of each training window.
CALIB_HOURS = 28 * 24

# Extreme-price hours: outside the 5th-95th percentile of the preceding week of actual prices.
EXTREME_WINDOW = 168
EXTREME_Q = 0.05


# Model selection rules (evaluation phase).
COVERAGE_TOL = 0.05               # a config is "calibrated" if its coverage is within 90% +- this
SIMPLICITY_TOL = 0.02             # configs within 2% of the best on MAE and Winkler count as equally accurate
SIG_LEVEL = 0.05                  # significance level of the Diebold-Mariano comparisons (Holm-adjusted)
SIG_TOP = 20                      # how many top configs are tested against the reference
# The series is assumed to start in early January (week 1 = first week of the year), so the test
# period (January-February) corresponds to week-of-year 0-8 and 48-51 (December-February).
WINTER_WEEKS = (8, 48)            # winter if week_of_year <= 8 or >= 48


def is_winter(origin: np.ndarray) -> np.ndarray:
    woy = (origin // 168) % 52
    return (woy <= WINTER_WEEKS[0]) | (woy >= WINTER_WEEKS[1])
