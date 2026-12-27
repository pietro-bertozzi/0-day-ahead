"""Fast sanity checks of the infrastructure (no model is trained):  PYTHONPATH=4-modeling:5-evaluation uv run python -m evaluation.checks"""
import numpy as np
import pandas as pd

from . import metrics as mt
from .selection import choose, config_table, optimism_check, rank_configs
from .significance import compare_to_reference, dm_test, fold_losses, holm
from .data import n_hours
from .settings import HORIZON, MIN_TRAIN_HOURS
from .validation import make_folds


def check_winkler() -> None:
    y, lo, hi = np.array([5.0, 12.0, -1.0]), np.zeros(3) + 0, np.array([10.0, 10.0, 10.0])
    # widths 10 each; misses: 2 above -> 20*2=40 ; 1 below -> 20*1=20 ; mean = (30 + 40 + 20) / 3
    assert abs(mt.winkler(y, lo, hi) - (30 + 40 + 20) / 3) < 1e-9


def check_f1() -> None:
    q_lo, q_hi = np.zeros(4), np.ones(4)
    y = np.array([2.0, 0.5, -1.0, 0.5])       # extreme: yes, no, yes, no
    p = np.array([2.0, 2.0, 0.5, 0.5])        # flagged:  yes, yes, no,  no
    s = mt.score(y, p, p - 1, p + 1, q_lo, q_hi)
    assert (s["precision_extreme"], s["recall_extreme"]) == (0.5, 0.5) and abs(s["f1_extreme"] - 0.5) < 1e-9
    assert abs(s["f1_upper"] - 2 / 3) < 1e-9 and s["f1_lower"] == 0.0   # upper: 1 hit, 1 false alarm; lower: 1 miss


def check_stats_match_simple_metrics() -> None:
    rng = np.random.default_rng(0)
    y, p = rng.normal(size=100), rng.normal(size=100)
    lo, hi = p - 1, p + 1
    s = mt.score(y, p, lo, hi, np.full(100, -1.0), np.full(100, 1.0))
    assert abs(s["mae"] - mt.mae(y, p)) < 1e-9 and abs(s["rmse"] - mt.rmse(y, p)) < 1e-9
    assert abs(s["winkler"] - mt.winkler(y, lo, hi)) < 1e-9


def check_significance() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(size=60)
    assert dm_test(a, a)[1] == 1.0
    stat, p = dm_test(a + 1.0 + rng.normal(scale=0.1, size=60), a)
    assert stat > 0 and p < 1e-6                                      # clearly worse -> positive, tiny p
    adj = holm(np.array([0.01, 0.04, 0.03]))
    assert np.allclose(adj, [0.03, 0.06, 0.06]) and (adj >= np.array([0.01, 0.04, 0.03])).all()


def check_selection_pipeline() -> None:
    """Fake runs: config 'good' is best, 'good_big' is as good but has more features, 'bad_cov' is
    uncalibrated, 'bad' is worse. Seeds and folds are simulated."""
    rng = np.random.default_rng(2)
    spec = {"good": (1.0, 5, 0.9), "good_big": (1.0, 20, 0.9), "bad": (2.0, 5, 0.9), "bad_cov": (0.5, 5, 0.5)}
    runs, folds = [], []
    for name, (err, nf, cov) in spec.items():
        for seed in (0, 1):
            rid = f"{name}-{seed}"
            runs.append({"run_id": rid, "config_id": name, "n_features": nf, "seconds": 1.0, "dataset": name,
                         "transform": "identity", "model": "m", "params": "[]", "interval": "conformal"})
            for f in range(10):
                n = 48.0
                row = {c: 0.0 for c in mt.STAT_COLS}
                row.update(n=n, abs_err=n * err * (1 + 0.05 * rng.normal()), sq_err=n * err ** 2,
                           winkler=n * err * 4, covered=n * cov, width=n * 2.0,
                           ext_tp=2.0, ext_fp=1.0, ext_fn=1.0 + err)
                folds.append({"run_id": rid, "fold": f, "origin": f * 72, "winter": False, **row})
    per_fold, runs_df = pd.DataFrame(folds), pd.DataFrame(runs)
    runs_df = runs_df.merge(mt.pool(per_fold, ["run_id"]), left_on="run_id", right_index=True)
    cfg = rank_configs(config_table(runs_df))
    assert not cfg.loc["bad_cov", "calibrated"] and cfg.loc["good", "calibrated"]
    ref, chosen = choose(cfg)
    assert ref in ("good", "good_big") and chosen == "good", (ref, chosen)   # simplicity breaks the tie
    assert cfg.loc["good", "pareto"] and not cfg.loc["bad", "pareto"]
    sig = compare_to_reference(fold_losses(per_fold, runs_df, "mae"), "good", ["good_big", "bad"])
    assert bool(sig.set_index("config_id").loc["bad", "distinguishable"])
    assert optimism_check(per_fold, runs_df)["selected_on_first_half"] in ("good", "good_big")


def check_folds() -> None:
    n = n_hours()
    folds = make_folds(n)
    assert folds[0].origin == MIN_TRAIN_HOURS
    assert folds[-1].origin + HORIZON <= n, "a forecast runs past the end of the data"
    assert all(b.origin - a.origin == HORIZON for a, b in zip(folds, folds[1:])), "forecasts must tile with no gap or overlap"
    assert n - (folds[-1].origin + HORIZON) < HORIZON, "the last forecast should end at the end of the data"
    assert len({(f.origin // 24) % 7 for f in folds}) == 7, "origins should cover every weekday"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("check_"):
            fn()
            print("ok", name)
