import pandas as pd

from src.models.baseline import (
    evaluate_baseline,
    time_split,
)


def sample_data() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "hour_timestamp": pd.date_range(
                "2025-01-01",
                periods=100,
                freq="h",
            ),
            "trip_count": list(range(100)),
            "lag_24h": list(range(100)),
        }
    )


def test_time_split():
    df = sample_data()

    train, test = time_split(
        df,
        train_ratio=0.8,
    )

    assert len(train) == 80
    assert len(test) == 20


def test_baseline_perfect_prediction():
    df = sample_data()

    metrics = evaluate_baseline(df)

    assert metrics["mae"] == 0
    assert metrics["rmse"] == 0
