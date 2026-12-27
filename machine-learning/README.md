# machine-learning

Phases 4-6. Code lives in the phase folders, as one importable package each:

- `4-modeling/modeling/`: what we vary: datasets (loaded, not built), target transforms, models, the experiment and the runner (the grid itself is a JSON file you pass in, see `4-modeling/configs/`).
- `5-evaluation/evaluation/`: the fixed ruler: settings, data loading, validation folds, metrics, evaluation of saved predictions, sanity checks.

Run everything from this folder with `PYTHONPATH=4-modeling:5-evaluation` (folder names with digits and hyphens are not importable on their own).

## Idea

Fix one validation scheme, then run every combination of the other axes and compare them on the
challenge metrics.

```
dataset x target transform x model x hyperparameters x interval method x seed
        each run -> all validation folds -> predictions on disk -> one metrics file per run
```

## Fixed validation scheme (`evaluation/settings.py`, `evaluation/validation.py`)

Time series, so no random splits. Expanding window, rolling origin: train on all hours before the
origin, forecast the next 48. The first origin comes after 52 weeks of history and a new forecast starts every
48 hours, so the forecasts tile the rest of the data with no gap and no overlap (183 folds). There is no
separate holdout: the optimism check in `evaluation.selection` estimates how much choosing a winner among many
runs inflates its score.

## Workflow

```bash
export PYTHONPATH=4-modeling:5-evaluation
uv run python -m evaluation.checks                              # sanity checks (folds, metrics, selection)
uv run python -m modeling.runner 4-modeling/configs/000001.json --count     # size of the grid, nothing executed
uv run python -m modeling.runner 4-modeling/configs/000001.json --workers 8 # run the grid; resumable, finished runs are skipped
uv run python -m evaluation.evaluate 1                          # one metrics file per run of experiment 000001
uv run python -m evaluation.selection 1                         # prints: ranking, Pareto, choice, significance, optimism
uv run python -m evaluation.selection 1 --season winter         # same, scored on winter folds only
```

Experiments are numbered with 6 digits: `4-modeling/configs/000001.json` is experiment 1; its predictions go to
`4-modeling/predictions/000001/` and its metrics to `5-evaluation/metrics/000001/`. Experiment 000000 is the
baseline (seasonal naive, same hour last week): run it once, every metrics file then shows its improvement over it.

Outputs (gitignored), one file per run with the same name (`dataset__transform__model__params__interval__seedN.json`):
`4-modeling/predictions/<experiment>/` (settings and run info first, then the predictions as a table with a header and
one row per line) and `5-evaluation/metrics/<experiment>/` (general fields, then the metrics for all folds and winter
folds and other folds, forecast day 1 and 2, and each hour of day 0-23). `evaluation.selection` compares runs and
prints its result; it writes no file.

## How a winner is chosen (`evaluation/selection.py`)

1. **Seeds -> configs:** mean and spread over seeds of every metric, so a lucky seed cannot win.
2. **Calibration filter:** configs whose coverage is not within 90% +- 5 points are excluded from the ranking
   (a narrow, miscalibrated interval can look good on Winkler).
3. **Composite rank:** mean normalised rank over MAE, RMSE, Winkler and extreme-hour F1 among calibrated
   configs. The organizers' weights are unknown, so all four count equally. A **Pareto front** is also flagged.
4. **Simplicity rule:** the reference is the composite-best config; the chosen one is the simplest (fewest
   features, then fastest) within 2% of it on MAE and Winkler. This implements the "simpler is favored" criterion.
5. **Significance:** Diebold-Mariano test of the next 20 configs against the reference on per-fold losses,
   Holm-adjusted; tells which configs are statistically indistinguishable from it.
6. **Optimism check:** select on the first half of the folds and re-score on the second half. The gap is the
   selection bias of picking one winner among thousands of configs.
7. **Season:** `--season winter` ranks on winter folds only. This assumes the series starts in early January
   (week 1), so that the January-February test period is weeks 0-8 and 48-51 of the year. Verify this assumption.
8. **Slices:** each run's metrics file also has blocks per forecast day (`forecast_day_1`, `forecast_day_2`) and per hour (`hour_of_day_0` ... `hour_of_day_23`), next to `all_folds`, `winter_folds` and `other_folds`.


## Extending

- **New values on any axis**: edit (or copy) a grid JSON in `4-modeling/configs/`; the runner takes it as input. Only new combinations run.
- **New model**: subclass `Model` in `modeling/models.py` and `@register` it.
- **Datasets / features**: not built here. Each dataset is a parquet file in
  `data/3-data-preparation/preprocessed/` (same rows as `train.csv`, columns `week, weekday, hour, lmp` +
  features). Features must respect the 48-hour rule: price or fuel information on hour t only from hours <= t-48.
  List the file names (without extension) under `datasets` in the config; `modeling/datasets.py` only loads them.
- **New metric**: add it to `evaluation/metrics.py` (as additive statistics if it needs pooling); no refit needed.

## Notes

- Intervals: `conformal` (residual quantiles on the last 28 days of each training window, works for every
  model) or `quantile` (native quantile regression, LightGBM).
- Metrics are pooled over folds. The extreme-hour F1 flags a forecast hour with the same previous-week
  thresholds used for the true price. The rules do not say whether the two tails are one class: `f1_extreme`
  pools them (a flag in the wrong tail still counts), `f1_upper` / `f1_lower` score each tail separately.
  State this choice in the report.
- Selection happens on validation only. Each metrics file also records `n_features` and `seconds`, since the
  rules favour simple models.
