import pandas as pd

from src.models.train import time_split


def test_time_split_keeps_future_separate():
    df = pd.DataFrame(
        {
            "hour_timestamp": (
                list(
                    pd.date_range(
                        "2025-01-01",
                        periods=10,
                        freq="h",
                    )
                )
                * 2
            ),
        }
    )

    df = df.sort_values(
        "hour_timestamp"
    ).reset_index(drop=True)

    train, test = time_split(
        df,
        test_fraction=0.2,
    )

    assert (
        train["hour_timestamp"].max()
        < test["hour_timestamp"].min()
    )