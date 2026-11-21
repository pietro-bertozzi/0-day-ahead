"""Seasonal-naive baselines. Point forecast = price ``lag`` hours earlier;
the 90% interval adds the 5th/95th percentile of the training-set lag errors."""
import numpy as np
import pandas as pd


def make_seasonal_naive(lag):
    def forecaster(train, test_inputs):
        y = train["lmp"].to_numpy()
        errors = y[lag:] - y[:-lag]
        q_lo, q_hi = np.percentile(errors, [5, 95])
        # test hour i is predicted from the price `lag` hours earlier; with lag >= 48
        # that value is always inside the training data
        h = len(test_inputs)
        point = np.array([y[len(y) + i - lag] for i in range(h)])
        return pd.DataFrame({"point": point, "lower": point + q_lo, "upper": point + q_hi})
    return forecaster
