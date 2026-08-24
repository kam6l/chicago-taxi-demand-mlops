from __future__ import annotations

from pathlib import Path

import pandas as pd

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


NUMERIC_COLUMNS = [
    "trip_seconds",
    "trip_miles",
    "pickup_community_area",
    "dropoff_community_area",
    "fare",
    "trip_total",
]


def convert_types(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df["trip_start_timestamp"] = pd.to_datetime(
        df["trip_start_timestamp"],
        errors="coerce",
    )

    df["trip_end_timestamp"] = pd.to_datetime(
        df["trip_end_timestamp"],
        errors="coerce",
    )

    for column in NUMERIC_COLUMNS:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce",
            )

    return df


def remove_invalid_rows(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Demand forecasting requires these two fields.
    df = df.dropna(
        subset=[
            "trip_start_timestamp",
            "pickup_community_area",
        ]
    )

    # Chicago has community areas numbered 1-77.
    df = df[
        df["pickup_community_area"].between(
            1,
            77,
        )
    ]

    # Remove impossible negative values.
    df = df[(df["trip_seconds"].isna()) | (df["trip_seconds"] >= 0)]

    df = df[(df["trip_miles"].isna()) | (df["trip_miles"] >= 0)]

    df = df[(df["fare"].isna()) | (df["fare"] >= 0)]

    df = df[(df["trip_total"].isna()) | (df["trip_total"] >= 0)]

    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    if "trip_id" not in df.columns:
        return df

    return df.drop_duplicates(
        subset=["trip_id"],
        keep="first",
    )


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    df = convert_types(df)

    df = remove_duplicates(df)

    df = remove_invalid_rows(df)

    df["pickup_community_area"] = df["pickup_community_area"].astype("int16")

    if "dropoff_community_area" in df.columns:
        df["dropoff_community_area"] = df["dropoff_community_area"].astype("Int16")

    return df.reset_index(drop=True)


def processed_path(raw_file: Path) -> Path:
    relative_path = raw_file.relative_to(RAW_DIR)

    return PROCESSED_DIR / relative_path


def process_file(raw_file: Path) -> tuple[int, int]:
    print(f"\nProcessing: {raw_file}")

    df = pd.read_parquet(raw_file)

    rows_before = len(df)

    clean_df = clean_dataframe(df)

    rows_after = len(clean_df)

    output_file = processed_path(raw_file)

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    clean_df.to_parquet(
        output_file,
        index=False,
    )

    removed = rows_before - rows_after

    print(f"  Before:  {rows_before:,}")
    print(f"  After:   {rows_after:,}")
    print(f"  Removed: {removed:,}")
    print(f"  Saved:   {output_file}")

    return rows_before, rows_after


def main() -> None:
    files = sorted(RAW_DIR.rglob("*.parquet"))

    if not files:
        raise RuntimeError("No parquet files found in data/raw/")

    total_before = 0
    total_after = 0

    for raw_file in files:
        before, after = process_file(raw_file)

        total_before += before
        total_after += after

    print("\n" + "=" * 50)

    print(f"Raw rows:       {total_before:,}")
    print(f"Processed rows: {total_after:,}")
    print(f"Removed rows:   {total_before - total_after:,}")


if __name__ == "__main__":
    main()
