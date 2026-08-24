from pathlib import Path

import pandas as pd


INPUT_DIR = Path("data/processed")

OUTPUT_DIR = Path("data/features")

OUTPUT_FILE = OUTPUT_DIR / "hourly_demand.parquet"


def load_processed_data() -> pd.DataFrame:
    files = list(
        INPUT_DIR.rglob("*.parquet")
    )

    if not files:
        raise RuntimeError(
            "No processed parquet files found."
        )

    frames = [
        pd.read_parquet(file)
        for file in files
    ]

    return pd.concat(
        frames,
        ignore_index=True,
    )


def build_hourly_demand(
    df: pd.DataFrame,
) -> pd.DataFrame:
    df = df.copy()

    df["hour_timestamp"] = (
        df["trip_start_timestamp"]
        .dt.floor("h")
    )

    demand = (
        df.groupby(
            [
                "hour_timestamp",
                "pickup_community_area",
            ]
        )
        .size()
        .reset_index(
            name="trip_count"
        )
    )

    return demand


def main() -> None:
    print("Loading processed data...")

    df = load_processed_data()

    print(
        f"Loaded {len(df):,} trips"
    )

    demand = build_hourly_demand(df)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    demand.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    print(
        f"Created {len(demand):,} "
        f"demand observations"
    )

    print(
        f"Saved: {OUTPUT_FILE}"
    )


if __name__ == "__main__":
    main()