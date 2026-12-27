"""Run files: 4-modeling/predictions/<run_id>.json (settings, run info, predictions as a table).

The run id is a 6-digit number (000000, 000001, ...) fixed by the "ids" of the config that creates the run. The
settings that define a run are the first fields of its file; `read_header` reads only those.
"""
import json
import re
from pathlib import Path

import pandas as pd

from .settings import PREDICTIONS_DIR

RUN_FILE = re.compile(r"^\d{6}\.json$")


def list_runs() -> list[Path]:
    return sorted(p for p in PREDICTIONS_DIR.glob("*.json") if RUN_FILE.match(p.name))


def read_header(path: Path) -> dict:
    """Everything in a run file before the predictions table (reads only the top of the file)."""
    with open(path) as f:
        text = f.read(8192)
    i = text.find('"predictions"')
    if i < 0:                                       # error file: small, no table
        return json.loads(path.read_text())
    return json.loads(text[:i].rstrip().rstrip(",") + "\n}")


def read_run(path: Path) -> tuple[dict, pd.DataFrame]:
    """(settings and run info, predictions with columns fold, t, point, lower, upper)."""
    d = json.loads(path.read_text())
    t = d.pop("predictions")
    return d, pd.DataFrame(t["rows"], columns=t["columns"])
