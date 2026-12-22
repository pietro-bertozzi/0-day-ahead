"""Run feature/manifest generation followed by subset-dataset generation."""

from __future__ import annotations

import argparse
from pathlib import Path

from generate_features import prepare_features
from generate_subset_datasets import generate_subset_datasets


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Run the data-preparation pipeline.")
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=project_root / "challenge-data" / "train.csv",
        help="Read-only source CSV (default: challenge-data/train.csv).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    prepared = prepare_features(args.input_csv.resolve())
    generate_subset_datasets(prepared)


if __name__ == "__main__":
    main()
