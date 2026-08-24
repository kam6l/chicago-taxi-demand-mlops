from pathlib import Path

import pandas as pd


INPUT_FILE = Path("data/features/hourly_demand.parquet")

OUTPUT_DIR = Path("data/features")
OUTPUT_FILE = OUTPUT_DIR / "training_features.parquet"


def load_demand_data() -> pd.DataFrame:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Demand dataset not found: {INPUT_FILE}"
        )

    df = pd.read_parquet(INPUT_FILE)

    df["hour_timestamp"] = pd.to_datetime(
        df["hour_timestamp"]
    )

    return df


def add_calendar_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    df = df.copy()

    df["hour"] = df["hour_timestamp"].dt.hour
    df["day_of_week"] = df["hour_timestamp"].dt.dayofweek
    df["month"] = df["hour_timestamp"].dt.month
    df["day_of_month"] = df["hour_timestamp"].dt.day

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype("int8")

    return df


def add_lag_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    df = df.copy()

    df = df.sort_values(
        [
            "pickup_community_area",
            "hour_timestamp",
        ]
    )

    grouped = df.groupby(
        "pickup_community_area"
    )["trip_count"]

    df["lag_1h"] = grouped.shift(1)
    df["lag_24h"] = grouped.shift(24)

    return df


def add_rolling_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    df = df.copy()

    df["rolling_mean_3h"] = (
        df.groupby("pickup_community_area")[
            "trip_count"
        ]
        .transform(
            lambda x: (
                x.shift(1)
                .rolling(window=3)
                .mean()
            )
        )
    )

    df["rolling_mean_6h"] = (
        df.groupby("pickup_community_area")[
            "trip_count"
        ]
        .transform(
            lambda x: (
                x.shift(1)
                .rolling(window=6)
                .mean()
            )
        )
    )

    df["rolling_mean_24h"] = (
        df.groupby("pickup_community_area")[
            "trip_count"
        ]
        .transform(
            lambda x: (
                x.shift(1)
                .rolling(window=24)
                .mean()
            )
        )
    )

    return df


def build_features(
    df: pd.DataFrame,
) -> pd.DataFrame:
    df = add_calendar_features(df)

    df = add_lag_features(df)

    df = add_rolling_features(df)

    return df


def main() -> None:
    print("Loading hourly demand dataset...")

    df = load_demand_data()

    print(f"Rows before features: {len(df):,}")

    features = build_features(df)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    features.to_parquet(
        OUTPUT_FILE,
        index=False,
    )

    print(
        f"Rows after features: {len(features):,}"
    )

    print(f"Saved to: {OUTPUT_FILE}")

    print("\nColumns:")
    for column in features.columns:
        print(f"- {column}")

    print("\nMissing values:")
    print(
        features.isna()
        .sum()
        .sort_values(ascending=False)
    )


if __name__ == "__main__":
    main()