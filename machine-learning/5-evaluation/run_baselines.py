"""Run the seasonal-naive baselines through the backtest and print the metrics."""
import pandas as pd

from backtest import load_train, run_backtest, summarize, origins
from baselines import make_seasonal_naive

if __name__ == "__main__":
    pd.set_option("display.width", 160)
    df = load_train()
    print(f"{len(df)} hours, {len(origins(df))} folds per window")
    for lag in (48, 168):
        preds = run_backtest(df, make_seasonal_naive(lag))
        print(f"\nseasonal naive, lag {lag}h")
        print(summarize(preds, df).round(3))
