"""Run a grid. The grid is a JSON file given as input (format: see experiment.load_grid). The file can have any name
(baseline.json, raw_all.json, ...) and states the ids of the runs it creates ("ids": [first, last]). Run N is
written to predictions/<N as 6 digits>.json. Runs whose file already exists are skipped.

  cd machine-learning
  export PYTHONPATH=4-modeling:5-evaluation
  uv run python -m modeling.runner 4-modeling/configs/baseline.json --count      # how many runs, nothing executed
  uv run python -m modeling.runner 4-modeling/configs/baseline.json --workers 8  # run the grid (resumable)
"""
import argparse
from multiprocessing import Pool
from pathlib import Path

from evaluation.settings import PREDICTIONS_DIR

from . import experiment as ex


def _init() -> None:
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def _work(args: tuple[ex.Spec, str, str]) -> dict:
    spec, run_id, config = args
    return ex.run(spec, run_id, config)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config", type=Path, help="grid config (JSON file)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--count", action="store_true", help="only count the runs")
    ap.add_argument("--limit", type=int, default=None, help="run only the first N pending runs")
    ap.add_argument("--retry-failed", action="store_true")
    a = ap.parse_args()

    grid = ex.load_grid(a.config)
    specs = ex.expand(grid)
    ids = ex.assign_ids(specs, grid["ids"])
    if a.retry_failed:
        for s in specs:
            (PREDICTIONS_DIR / f"{ids[s]}.error.json").unlink(missing_ok=True)
    pending = [(s, ids[s], a.config.stem) for s in specs if not ex.is_done(ids[s])]
    print(f"{a.config.stem}: {len(specs)} runs (ids {grid['ids'][0]}-{grid['ids'][1]}), {len(pending)} pending")
    if a.count:
        return
    pending = pending[:a.limit]
    with Pool(a.workers, initializer=_init) as pool:
        for i, res in enumerate(pool.imap_unordered(_work, pending, chunksize=4), 1):
            if "error" in res:
                print("FAILED", res["run_id"], res["error"])
            if i % 50 == 0 or i == len(pending):
                print(f"{i}/{len(pending)}")


if __name__ == "__main__":
    main()
