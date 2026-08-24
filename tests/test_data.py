import pandas as pd

from src.data.clean import clean_dataframe


def sample_dataframe() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "trip_id": [
                "1",
                "2",
                "3",
            ],
            "trip_start_timestamp": [
                "2025-01-01T10:00:00",
                "2025-01-01T11:00:00",
                None,
            ],
            "trip_end_timestamp": [
                "2025-01-01T10:20:00",
                "2025-01-01T11:15:00",
                None,
            ],
            "trip_seconds": [
                "1200",
                "900",
                "500",
            ],
            "trip_miles": [
                "3.5",
                "2.0",
                "1.0",
            ],
            "pickup_community_area": [
                "8",
                "32",
                "10",
            ],
            "dropoff_community_area": [
                "32",
                "8",
                "12",
            ],
            "fare": [
                "15.5",
                "11.0",
                "8.0",
            ],
            "trip_total": [
                "18.5",
                "14.0",
                "10.0",
            ],
        }
    )


def test_clean_dataframe_removes_missing_timestamp():
    df = sample_dataframe()

    cleaned = clean_dataframe(df)

    assert len(cleaned) == 2


def test_pickup_area_is_integer():
    df = sample_dataframe()

    cleaned = clean_dataframe(df)

    assert cleaned["pickup_community_area"].dtype == "int16"


def test_timestamp_is_datetime():
    df = sample_dataframe()

    cleaned = clean_dataframe(df)

    assert pd.api.types.is_datetime64_any_dtype(
        cleaned["trip_start_timestamp"]
    )


def test_invalid_community_area_removed():
    df = sample_dataframe()

    df.loc[0, "pickup_community_area"] = "100"

    cleaned = clean_dataframe(df)

    assert 100 not in cleaned["pickup_community_area"].values