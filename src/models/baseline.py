from pathlib import Path

import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "data"
    / "features"
    / "training_features.parquet"
)

def load_data() -> pd.DataFrame:
    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Training data not found: {DATA_FILE}"
        )

    df = pd.read_parquet(DATA_FILE)

    df["hour_timestamp"] = pd.to_datetime(
        df["hour_timestamp"]
    )

    return df.sort_values("hour_timestamp")


def time_split(
    df: pd.DataFrame,
    train_ratio: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    split_index = int(len(df) * train_ratio)

    train = df.iloc[:split_index].copy()
    test = df.iloc[split_index:].copy()

    return train, test


def evaluate_baseline(
    test: pd.DataFrame,
) -> dict[str, float]:
    valid = test.dropna(
        subset=[
            "trip_count",
            "lag_24h",
        ]
    )

    y_true = valid["trip_count"]

    y_pred = valid["lag_24h"]

    mae = mean_absolute_error(
        y_true,
        y_pred,
    )

    rmse = mean_squared_error(
        y_true,
        y_pred,
    ) ** 0.5

    return {
        "mae": mae,
        "rmse": rmse,
        "rows": float(len(valid)),
    }


def main() -> None:
    df = load_data()

    train, test = time_split(df)

    print(f"Total rows: {len(df):,}")
    print(f"Train rows: {len(train):,}")
    print(f"Test rows:  {len(test):,}")

    print("\nTrain period:")
    print(
        train["hour_timestamp"].min(),
        "→",
        train["hour_timestamp"].max(),
    )

    print("\nTest period:")
    print(
        test["hour_timestamp"].min(),
        "→",
        test["hour_timestamp"].max(),
    )

    metrics = evaluate_baseline(test)

    print("\nBaseline results")
    print("=" * 40)

    print(
        f"MAE:  {metrics['mae']:.2f}"
    )

    print(
        f"RMSE: {metrics['rmse']:.2f}"
    )

    print(
        f"Rows: {int(metrics['rows']):,}"
    )


if __name__ == "__main__":
    main()