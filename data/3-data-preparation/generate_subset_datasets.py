"""Generate every manifest-defined feature subset as a CSV dataset."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import pandas as pd

from generate_features import PreparedFeatures, TARGET, prepare_features


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Generate every feature-subset dataset."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=project_root / "challenge-data" / "train.csv",
        help="Read-only source CSV (default: challenge-data/train.csv).",
    )
    return parser.parse_args()


def write_subset(
    prepared: PreparedFeatures,
    columns: list[str],
    output_path: Path,
) -> None:
    row_count = len(prepared.numeric_table)
    with output_path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, lineterminator="\n")
        writer.writerow(columns)
        for row_index in range(row_count):
            writer.writerow(
                [prepared.text_columns[column][row_index] for column in columns]
            )


def assert_roundtrip(
    prepared: PreparedFeatures,
    selected: list[str],
    output_path: Path,
) -> None:
    expected = prepared.numeric_table.loc[:, [TARGET, *selected]]
    actual = pd.read_csv(output_path)
    pd.testing.assert_frame_equal(
        expected,
        actual,
        check_dtype=True,
        check_exact=True,
    )


def generate_subset_datasets(prepared: PreparedFeatures) -> int:
    output_dir = prepared.preprocessed_dir / "features"
    output_dir.mkdir(parents=True, exist_ok=True)

    with prepared.feature_subsets_path.open(
        "r", encoding="utf-8", newline=""
    ) as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError("Feature-subset manifest has no header")
        manifest_features = reader.fieldnames[2:-2]
        if manifest_features != prepared.feature_names:
            raise ValueError(
                "Manifest feature order does not match the prepared feature table"
            )
        manifest_rows = list(reader)

    expected_count = 2 ** len(prepared.feature_names)
    if len(manifest_rows) != expected_count:
        raise ValueError(
            f"Expected {expected_count} manifest rows, found {len(manifest_rows)}"
        )

    expected_paths: set[Path] = set()
    verification_ids = {0, 1, 2 ** (len(prepared.feature_names) - 1), expected_count - 1}
    for expected_id, row in enumerate(manifest_rows):
        subset_id = int(row["subset_id"])
        if subset_id != expected_id:
            raise ValueError("Manifest subset IDs are not consecutive and ordered")
        selected = [
            feature
            for feature in prepared.feature_names
            if int(row[feature])
        ]
        output_path = output_dir / f"subset_{subset_id:03d}.csv"
        expected_paths.add(output_path)
        write_subset(prepared, [TARGET, *selected], output_path)
        if subset_id in verification_ids:
            assert_roundtrip(prepared, selected, output_path)

    actual_paths = set(output_dir.glob("subset_*.csv"))
    unexpected_paths = actual_paths - expected_paths
    missing_paths = expected_paths - actual_paths
    if unexpected_paths or missing_paths:
        raise ValueError(
            "Subset output mismatch: "
            f"unexpected={sorted(path.name for path in unexpected_paths)}, "
            f"missing={sorted(path.name for path in missing_paths)}"
        )

    print(f"output_directory: {output_dir}")
    print(f"datasets_generated: {len(actual_paths)}")
    print("dataset_validation: passed")
    return len(actual_paths)


def main() -> None:
    args = parse_args()
    prepared = prepare_features(args.input_csv.resolve())
    generate_subset_datasets(prepared)


if __name__ == "__main__":
    main()
