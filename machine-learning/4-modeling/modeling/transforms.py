"""Target transformations, fitted on each training window. Models learn in the transformed space;
predictions (and intervals) are mapped back to price before any metric is computed."""
from typing import Self

import numpy as np


class Identity:
    def fit(self, y: np.ndarray) -> Self:
        return self

    def forward(self, y: np.ndarray) -> np.ndarray:
        return np.asarray(y, dtype=float)

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return np.asarray(z, dtype=float)


class Asinh:
    """arcsinh((y - median) / scale): log-like on spikes, defined for negative prices."""

    def fit(self, y: np.ndarray) -> Self:
        self.mu = float(np.median(y))
        self.s = float(np.std(y)) or 1.0
        return self

    def forward(self, y: np.ndarray) -> np.ndarray:
        return np.arcsinh((np.asarray(y, dtype=float) - self.mu) / self.s)

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return np.sinh(np.asarray(z, dtype=float)) * self.s + self.mu


class Log:
    """log(y - min_train + 1); inverse is floored at the training minimum."""

    def fit(self, y: np.ndarray) -> Self:
        self.lo = float(np.min(y))
        return self

    def forward(self, y: np.ndarray) -> np.ndarray:
        return np.log(np.maximum(np.asarray(y, dtype=float) - self.lo, 0.0) + 1.0)

    def inverse(self, z: np.ndarray) -> np.ndarray:
        return np.exp(np.asarray(z, dtype=float)) - 1.0 + self.lo


# Alternatives not implemented yet, to try later (they come from the electricity-price forecasting literature,
# written from memory, check the papers before relying on the details). To add one: write a class with
# fit / forward / inverse like the ones above and add it to TRANSFORMS; then its name works in any config.
#
#   box_cox      y' = (y^lambda - 1) / lambda, with lambda fitted on the training window. Needs positive prices,
#                so shift them first (as Log does). A family that contains the log (lambda -> 0) and identity (lambda = 1).
#   mirror_log   log-like for large positive AND large negative prices, close to linear around the median.
#                Another variance-stabilizing transform, in the same family as asinh.
#   deseasonalize
#                subtract the average price of each (weekday, hour) of the training window, model what is left,
#                add the profile back in inverse. Removes the daily and weekly pattern before the model sees it.
#   rank         replace each price by its percentile in the training window (inverse: look the percentile up).
#                Very robust to spikes, but cannot predict a price beyond the training range.
#   per_hour_standardize
#                subtract the mean and divide by the standard deviation of each hour of the day, separately.
#
# Whatever is added, the inverse must map forecasts AND interval bounds back to price before any metric.
TRANSFORMS = {"identity": Identity, "asinh": Asinh, "log": Log}


def make_transform(name: str) -> Identity | Asinh | Log:
    return TRANSFORMS[name]()
