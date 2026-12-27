"""The fixed validation scheme: expanding window, rolling origin.

Fold with origin o: train on hours [0, o), forecast hours [o, o + 48). The first origin comes after
MIN_TRAIN_HOURS of history, the next one 48 hours later, and so on until the data ends. Consecutive
forecasts therefore tile the period with no gap and no overlap (the last <48 hours of data are left over).
"""
from dataclasses import dataclass

from .settings import HORIZON, MIN_TRAIN_HOURS, ORIGIN_STEP


@dataclass(frozen=True)
class Fold:
    index: int
    origin: int          # first forecast hour; training uses hours < origin

    @property
    def target(self) -> range:
        return range(self.origin, self.origin + HORIZON)


def make_folds(n: int) -> list[Fold]:
    last = n - HORIZON
    return [Fold(i, o) for i, o in enumerate(range(MIN_TRAIN_HOURS, last + 1, ORIGIN_STEP))]
