import pandas as pd

from src.features.build_features import (
    add_calendar_features,
    add_lag_features,
)


def sample_demand_data(periods: int = 30) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "hour_timestamp": pd.date_range(
                "2025-01-01",
                periods=periods,
                freq="h",
            ),
            "pickup_community_area": [8] * periods,
            "trip_count": list(range(periods)),
        }
    )


def test_calendar_features():
    df = sample_demand_data()

    result = add_calendar_features(df)

    assert "hour" in result.columns
    assert "day_of_week" in result.columns
    assert "is_weekend" in result.columns


def test_lag_1h():
    df = sample_demand_data()

    result = add_lag_features(df)

    assert pd.isna(result.iloc[0]["lag_1h"])

    assert result.iloc[1]["lag_1h"] == 0

    assert result.iloc[2]["lag_1h"] == 1


def test_lag_24h():
    df = sample_demand_data()

    result = add_lag_features(df)

    assert pd.isna(result.iloc[23]["lag_24h"])

    assert result.iloc[24]["lag_24h"] == 0

    assert result.iloc[25]["lag_24h"] == 1


def test_lag_168h():
    df = sample_demand_data(periods=200)

    result = add_lag_features(df)

    assert pd.isna(result.iloc[167]["lag_168h"])

    assert result.iloc[168]["lag_168h"] == 0

    assert result.iloc[169]["lag_168h"] == 1
