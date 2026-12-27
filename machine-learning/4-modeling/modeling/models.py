"""Model registry. To add a model: subclass Model, set `name`, and decorate with @register.

A model is fitted on a feature DataFrame and a (transformed) target and predicts a point forecast.
Intervals come either from the generic conformal wrapper (any model), from native quantile
regression (models with `quantile = True`), or from both together (cqr).
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self

import numpy as np
import pandas as pd

from evaluation.settings import HORIZON

if TYPE_CHECKING:
    from lightgbm import LGBMRegressor

REGISTRY: dict[str, type[Model]] = {}


def register(cls: type[Model]) -> type[Model]:
    REGISTRY[cls.name] = cls
    return cls


class Model:
    name = ""
    stochastic = False      # if False the runner uses a single seed
    quantile = False        # supports interval='quantile' and 'cqr'
    raw_target = False      # predicts in price units from raw columns: only the identity transform applies
    uses_features = True    # False: the model ignores the dataset's columns (it only reads the price history)

    def __init__(self, seed: int = 0, history: np.ndarray | None = None, **params: Any) -> None:
        """`history`: the prices known at forecast time (hours before the origin), for models that read them."""
        self.seed, self.history, self.params = seed, history, params

    @classmethod
    def requires(cls, params: dict[str, Any]) -> list[str]:
        """Feature columns the model cannot work without."""
        return []

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        raise NotImplementedError

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        raise NotImplementedError

    def fit_quantiles(self, X: pd.DataFrame, y: np.ndarray, lo: float, hi: float) -> Self:
        raise NotImplementedError

    def predict_quantiles(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        raise NotImplementedError


def make_model(name: str, params: dict[str, Any], seed: int, history: np.ndarray | None = None) -> Model:
    return REGISTRY[name](seed=seed, history=history, **params)


@register
class SeasonalNaive(Model):
    """The baseline: forecast = the price `lag` hours before the target hour (lag 168 = same hour last week).
    No learning, no features: it reads the known price history. A lag below 48 hours would need a price that
    is not yet known for the second forecast day, so it is refused (and the index lookup would fail anyway)."""
    name = "seasonal_naive"
    raw_target = True
    uses_features = False

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        self.lag = int(self.params.get("lag", 168))
        if self.lag < HORIZON:
            raise ValueError(f"seasonal_naive lag must be at least {HORIZON} hours, got {self.lag}")
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.history[X.index.to_numpy() - self.lag]


class Linear(Model):
    """One-hot hour and weekday, scaled numbers, then a linear model chosen by the subclass."""

    def _estimator(self) -> Any:
        raise NotImplementedError

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        from sklearn.compose import ColumnTransformer
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import OneHotEncoder, StandardScaler

        cat = [c for c in ("hour", "weekday") if c in X.columns]
        num = [c for c in X.columns if c not in cat]
        pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                                 ("num", StandardScaler(), num)])
        self.m = make_pipeline(pre, self._estimator()).fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.m.predict(X)


@register
class Ridge(Linear):
    name = "ridge"

    def _estimator(self) -> Any:
        from sklearn.linear_model import Ridge as _Ridge
        return _Ridge(alpha=self.params.get("alpha", 1.0))


@register
class Lasso(Linear):
    """Like ridge, but the penalty can set coefficients exactly to zero (it drops the features that do not help)."""
    name = "lasso"

    def _estimator(self) -> Any:
        from sklearn.linear_model import Lasso as _Lasso
        return _Lasso(alpha=self.params.get("alpha", 0.01), max_iter=5000)


@register
class LightGBM(Model):
    name = "lightgbm"
    stochastic = True
    quantile = True

    def _new(self, **extra: Any) -> LGBMRegressor:
        from lightgbm import LGBMRegressor
        p = dict(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                 subsample=0.8, colsample_bytree=0.8)
        p.update(self.params)
        return LGBMRegressor(subsample_freq=1, random_state=self.seed, n_jobs=1, verbose=-1, **p, **extra)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        self.m = self._new().fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.m.predict(X)

    def fit_quantiles(self, X: pd.DataFrame, y: np.ndarray, lo: float, hi: float) -> Self:
        self.mlo = self._new(objective="quantile", alpha=lo).fit(X, y)
        self.mhi = self._new(objective="quantile", alpha=hi).fit(X, y)
        return self

    def predict_quantiles(self, X: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        return self.mlo.predict(X), self.mhi.predict(X)


@register
class ExtraTrees(Model):
    name = "extra_trees"
    stochastic = True

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        from sklearn.ensemble import ExtraTreesRegressor
        p = dict(n_estimators=200, min_samples_leaf=5, max_features=0.5)
        p.update(self.params)
        self.m = ExtraTreesRegressor(random_state=self.seed, n_jobs=1, **p).fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.m.predict(X)


@register
class PerHour(Model):
    """One model for each hour of the day (24 fits), a common set-up in the electricity-price literature.
    params: base = 'ridge' or 'lasso' (the model fitted per hour), plus that model's own parameters (alpha).
    The dataset must contain the 'hour' column, which selects the model and is not passed on."""
    name = "per_hour"

    @classmethod
    def requires(cls, params: dict[str, Any]) -> list[str]:
        return ["hour"]

    def _base(self) -> Model:
        p = dict(self.params)
        base = p.pop("base", "lasso")
        if base not in ("ridge", "lasso"):
            raise ValueError(f"per_hour base must be ridge or lasso, got {base}")
        return REGISTRY[base](seed=self.seed, **p)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        hours = X["hour"].to_numpy()
        self.models = {h: self._base().fit(X[hours == h].drop(columns="hour"), y[hours == h]) for h in range(24)}
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        hours, out = X["hour"].to_numpy(), np.empty(len(X))
        for h, m in self.models.items():
            sel = hours == h
            if sel.any():
                out[sel] = m.predict(X[sel].drop(columns="hour"))
        return out


@register
class Combo(Model):
    """Forecast combination: the average of the point forecasts of several models, each with fixed settings
    (ridge alpha 10, lasso alpha 0.01, lightgbm and extra_trees defaults). params: members = 'ridge+lightgbm'."""
    name = "combo"
    stochastic = True
    FIXED: dict[str, dict[str, Any]] = {"ridge": {"alpha": 10.0}, "lasso": {"alpha": 0.01}, "lightgbm": {}, "extra_trees": {}}

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        names = str(self.params["members"]).split("+")
        self.ms = [REGISTRY[n](seed=self.seed, **self.FIXED[n]).fit(X, y) for n in names]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.mean([m.predict(X) for m in self.ms], axis=0)
