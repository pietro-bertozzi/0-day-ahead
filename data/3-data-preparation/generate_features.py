"""Generate feature columns and maintain append-only feature manifests.

New engineered features should be added in ``generate_new_features``. Existing
feature order is immutable: every new feature is appended as a more-significant
bit so all existing subset IDs keep the same meaning.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from numbers import Integral, Real
from pathlib import Path

import pandas as pd


TARGET = "lmp"
TIME_COLUMNS = ["week", "weekday", "hour"]
FORECAST_HORIZON = 48
RECENT_LMP_WINDOW = 24
LMP_STD_DDOF = 1
RAW_FEATURES = [
    ("week", 1),
    ("weekday", 1),
    ("hour", 1),
    ("load_local", 1),
    ("load_system", 1),
    ("solar_local", 1),
    ("solar_system", 1),
    ("fuel_price", 0),
]


@dataclass(frozen=True)
class GeneratedFeature:
    """One newly engineered feature and its forecast-time availability."""

    name: str
    values: pd.Series
    available_at_forecast: int


@dataclass
class PreparedFeatures:
    """Complete in-memory feature table shared with the subset generator."""

    numeric_table: pd.DataFrame
    text_columns: dict[str, list[str]]
    feature_names: list[str]
    feature_available_path: Path
    feature_subsets_path: Path
    preprocessed_dir: Path


def repeat_value_at_forecast_origin(values: pd.Series) -> pd.Series:
    """Repeat each 48-hour block's last observed value across its target rows.

    Rows are aligned in consecutive forecast blocks from the beginning of the
    dataset. For a block beginning at row ``b``, its forecast origin is row
    ``b - 1``. The first block has no earlier observation and is therefore NaN.
    A final partial block uses the same convention.
    """

    positions = pd.Series(range(len(values)), index=values.index)
    origin_positions = positions - (positions % FORECAST_HORIZON) - 1
    repeated = pd.Series(float("nan"), index=values.index, dtype="float64")
    valid = origin_positions >= 0
    repeated.loc[valid] = values.iloc[
        origin_positions.loc[valid].to_numpy()
    ].to_numpy(dtype=float)
    return repeated


def generate_new_features(table: pd.DataFrame) -> list[GeneratedFeature]:
    """Return newly engineered features in permanent append order.

    Price and fuel features are constructed from information available at the
    forecast origin. The recent-LMP standard deviation is the sample standard
    deviation (``ddof=1``). Add future columns without changing or reordering
    these definitions.
    """

    recent_lmp = table[TARGET].rolling(
        window=RECENT_LMP_WINDOW,
        min_periods=RECENT_LMP_WINDOW,
    )
    return [
        GeneratedFeature(
            name="residual_load_local_candidate",
            values=table["load_local"] - table["solar_local"],
            available_at_forecast=1,
        ),
        GeneratedFeature(
            name="lmp_lag_48",
            values=table[TARGET].shift(FORECAST_HORIZON),
            available_at_forecast=1,
        ),
        GeneratedFeature(
            name="fuel_price_last",
            values=repeat_value_at_forecast_origin(table["fuel_price"]),
            available_at_forecast=1,
        ),
        GeneratedFeature(
            name="lmp_mean_last_24",
            values=repeat_value_at_forecast_origin(recent_lmp.mean()),
            available_at_forecast=1,
        ),
        GeneratedFeature(
            name="lmp_std_last_24",
            values=repeat_value_at_forecast_origin(
                recent_lmp.std(ddof=LMP_STD_DDOF)
            ),
            available_at_forecast=1,
        ),
    ]


def parse_args() -> argparse.Namespace:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(
        description="Generate features and update append-only manifests."
    )
    parser.add_argument(
        "--input-csv",
        type=Path,
        default=project_root / "challenge-data" / "train.csv",
        help="Read-only source CSV (default: challenge-data/train.csv).",
    )
    return parser.parse_args()


def read_source_text(path: Path) -> tuple[list[str], dict[str, list[str]]]:
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if not reader.fieldnames:
            raise ValueError(f"Input CSV has no header: {path}")
        columns = {column: [] for column in reader.fieldnames}
        for row in reader:
            for column in reader.fieldnames:
                columns[column].append(row[column])
        return reader.fieldnames, columns


def validate_time_index(table: pd.DataFrame) -> dict[str, object]:
    time_index = table[TIME_COLUMNS]
    duplicate_count = int(time_index.duplicated().sum())
    ordinal_hour = (
        (table["week"] - 1) * 7 * 24
        + (table["weekday"] - 1) * 24
        + table["hour"]
    )
    hour_steps = ordinal_hour.diff().iloc[1:]
    order_violations = int((hour_steps < 0).sum())
    gap_transitions = int((hour_steps > 1).sum())
    missing_hours = int((hour_steps[hour_steps > 1] - 1).sum())

    if duplicate_count:
        raise ValueError(f"Found {duplicate_count} duplicate hourly keys")
    if order_violations:
        raise ValueError(
            "Input rows are not chronological; refusing to reorder the time series"
        )
    if gap_transitions:
        raise ValueError(
            f"Found {gap_transitions} gap transitions "
            f"({missing_hours} missing hours)"
        )

    return {
        "rows": len(table),
        "duplicates": duplicate_count,
        "order_violations": order_violations,
        "gap_transitions": gap_transitions,
        "missing_hours": missing_hours,
        "first_time": tuple(int(value) for value in time_index.iloc[0]),
        "last_time": tuple(int(value) for value in time_index.iloc[-1]),
    }


def value_to_text(value: object) -> str:
    if pd.isna(value):
        return ""
    if isinstance(value, Integral):
        return str(int(value))
    if isinstance(value, Real):
        return format(float(value), ".17g")
    return str(value)


def validate_feature_definitions(
    definitions: list[tuple[str, int]],
) -> None:
    names = [name for name, _ in definitions]
    if not names or len(names) != len(set(names)):
        raise ValueError("Feature definitions must have unique, non-empty names")
    if TARGET in names:
        raise ValueError(f"Target column {TARGET!r} cannot be a candidate feature")
    if any(available not in {0, 1} for _, available in definitions):
        raise ValueError("Feature availability must be 0 or 1")


def update_feature_available(
    path: Path,
    definitions: list[tuple[str, int]],
) -> int:
    existing: list[tuple[str, int]] = []
    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            expected_header = ["feature", "available_at_forecast"]
            if reader.fieldnames != expected_header:
                raise ValueError(
                    f"Expected {expected_header} in {path}, found {reader.fieldnames}"
                )
            existing = [
                (row["feature"], int(row["available_at_forecast"]))
                for row in reader
            ]

    if definitions[: len(existing)] != existing:
        raise ValueError(
            "Existing feature definitions changed or were reordered; "
            "features are append-only"
        )

    added_count = len(definitions) - len(existing)
    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.writer(destination, lineterminator="\n")
        writer.writerow(["feature", "available_at_forecast"])
        writer.writerows(definitions)
    return added_count


def manifest_row(
    subset_id: int,
    definitions: list[tuple[str, int]],
) -> dict[str, int | str]:
    flags = [
        (subset_id >> feature_index) & 1
        for feature_index in range(len(definitions))
    ]
    selected = [
        name for (name, _), flag in zip(definitions, flags) if flag
    ]
    uses_unavailable = int(
        any(
            flag and not available
            for (_, available), flag in zip(definitions, flags)
        )
    )
    return {
        "subset_id": subset_id,
        "n_features": sum(flags),
        **{
            name: flag
            for (name, _), flag in zip(definitions, flags)
        },
        "features": "|".join(selected),
        "uses_unavailable": uses_unavailable,
    }


def validate_existing_manifest(
    rows: list[dict[str, str]],
    existing_features: list[str],
    definitions: list[tuple[str, int]],
) -> None:
    expected_count = 2 ** len(existing_features)
    if len(rows) != expected_count:
        raise ValueError(
            f"Existing manifest has {len(rows)} rows; expected {expected_count}"
        )

    existing_definitions = definitions[: len(existing_features)]
    for expected_id, row in enumerate(rows):
        if int(row["subset_id"]) != expected_id:
            raise ValueError("Existing subset IDs are not consecutive and ordered")
        expected = manifest_row(expected_id, existing_definitions)
        for column, expected_value in expected.items():
            if str(row[column]) != str(expected_value):
                raise ValueError(
                    f"Existing manifest mismatch for subset_id {expected_id}, "
                    f"column {column}"
                )


def update_feature_subsets(
    path: Path,
    definitions: list[tuple[str, int]],
) -> int:
    feature_names = [name for name, _ in definitions]
    existing_rows: list[dict[str, str]] = []
    existing_features: list[str] = []

    if path.exists():
        with path.open("r", encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source)
            if not reader.fieldnames:
                raise ValueError(f"Manifest has no header: {path}")
            if reader.fieldnames[:2] != ["subset_id", "n_features"]:
                raise ValueError("Manifest must start with subset_id,n_features")
            if reader.fieldnames[-2:] != ["features", "uses_unavailable"]:
                raise ValueError(
                    "Manifest must end with features,uses_unavailable"
                )
            existing_features = reader.fieldnames[2:-2]
            existing_rows = list(reader)

        if feature_names[: len(existing_features)] != existing_features:
            raise ValueError(
                "Existing manifest features changed or were reordered; "
                "feature columns are append-only"
            )
        validate_existing_manifest(
            existing_rows,
            existing_features,
            definitions,
        )

    previous_count = len(existing_rows)
    total_count = 2 ** len(definitions)
    fieldnames = [
        "subset_id",
        "n_features",
        *feature_names,
        "features",
        "uses_unavailable",
    ]
    all_rows = [manifest_row(subset_id, definitions) for subset_id in range(total_count)]

    with path.open("w", encoding="utf-8", newline="") as destination:
        writer = csv.DictWriter(
            destination,
            fieldnames=fieldnames,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(all_rows)

    return total_count - previous_count


def prepare_features(input_csv: Path) -> PreparedFeatures:
    script_dir = Path(__file__).resolve().parent
    preprocessed_dir = script_dir / "preprocessed"
    feature_available_path = preprocessed_dir / "feature_available.csv"
    feature_subsets_path = preprocessed_dir / "feature_subsets.csv"

    if not input_csv.is_file():
        raise FileNotFoundError(f"Input CSV not found: {input_csv}")

    numeric_source = pd.read_csv(input_csv)
    source_header, text_columns = read_source_text(input_csv)
    if source_header != numeric_source.columns.tolist():
        raise ValueError("Text and pandas readers returned different source columns")
    if any(len(values) != len(numeric_source) for values in text_columns.values()):
        raise ValueError("Text and pandas readers returned different row counts")

    raw_feature_names = [name for name, _ in RAW_FEATURES]
    expected_source_columns = [
        "week",
        "weekday",
        "hour",
        TARGET,
        "load_local",
        "load_system",
        "solar_local",
        "solar_system",
        "fuel_price",
    ]
    if source_header != expected_source_columns:
        raise ValueError(
            f"Expected source columns {expected_source_columns}, found {source_header}. "
            "Declare new raw columns and their availability before using them."
        )

    checks = validate_time_index(numeric_source)
    definitions = list(RAW_FEATURES)
    generated_features = generate_new_features(numeric_source.copy())
    for generated in generated_features:
        if generated.name in text_columns:
            raise ValueError(f"Duplicate generated feature: {generated.name}")
        if len(generated.values) != len(numeric_source):
            raise ValueError(
                f"Generated feature {generated.name!r} has the wrong row count"
            )
        numeric_source[generated.name] = generated.values.to_numpy()
        text_columns[generated.name] = [
            value_to_text(value) for value in generated.values
        ]
        definitions.append(
            (generated.name, generated.available_at_forecast)
        )

    validate_feature_definitions(definitions)
    feature_names = [name for name, _ in definitions]
    if feature_names[: len(raw_feature_names)] != raw_feature_names:
        raise ValueError("Raw feature order changed")

    numeric_table = numeric_source.loc[:, [*feature_names, TARGET]].copy()
    preprocessed_dir.mkdir(parents=True, exist_ok=True)
    feature_count_added = update_feature_available(
        feature_available_path,
        definitions,
    )
    subset_count_added = update_feature_subsets(
        feature_subsets_path,
        definitions,
    )

    print(f"rows: {checks['rows']}")
    print(f"duplicates: {checks['duplicates']}")
    print(f"order_violations: {checks['order_violations']}")
    print(f"gap_transitions: {checks['gap_transitions']}")
    print(f"missing_hours: {checks['missing_hours']}")
    print(f"first_time: {checks['first_time']}")
    print(f"last_time: {checks['last_time']}")
    print(f"feature_count: {len(feature_names)}")
    print(f"features_appended: {feature_count_added}")
    print(f"subset_count: {2 ** len(feature_names)}")
    print(f"subsets_appended: {subset_count_added}")

    return PreparedFeatures(
        numeric_table=numeric_table,
        text_columns=text_columns,
        feature_names=feature_names,
        feature_available_path=feature_available_path,
        feature_subsets_path=feature_subsets_path,
        preprocessed_dir=preprocessed_dir,
    )


def main() -> None:
    args = parse_args()
    prepare_features(args.input_csv.resolve())


if __name__ == "__main__":
    main()
