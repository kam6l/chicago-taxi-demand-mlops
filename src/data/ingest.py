from __future__ import annotations

import os
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

API_URL = "https://data.cityofchicago.org/resource/ajtu-isnz.json"

OUTPUT_DIR = Path("data/raw")

PAGE_SIZE = 50_000

START_DATE = date(2025, 1, 1)
END_DATE = date(2025, 1, 8)


COLUMNS = [
    "trip_id",
    "trip_start_timestamp",
    "trip_end_timestamp",
    "trip_seconds",
    "trip_miles",
    "pickup_community_area",
    "dropoff_community_area",
    "fare",
    "trip_total",
    "payment_type",
    "company",
]


def create_session() -> requests.Session:
    session = requests.Session()

    app_token = os.getenv("CHICAGO_APP_TOKEN")

    if app_token:
        session.headers.update(
            {
                "X-App-Token": app_token,
            }
        )

    return session


def build_params(
    start_date: date,
    end_date: date,
    offset: int,
) -> dict[str, str | int]:
    start = f"{start_date.isoformat()}T00:00:00"
    end = f"{end_date.isoformat()}T00:00:00"

    return {
        "$select": ",".join(COLUMNS),
        "$where": (
            f"trip_start_timestamp >= '{start}' AND trip_start_timestamp < '{end}'"
        ),
        "$order": "trip_start_timestamp,trip_id",
        "$limit": PAGE_SIZE,
        "$offset": offset,
    }


def fetch_page(
    session: requests.Session,
    start_date: date,
    end_date: date,
    offset: int,
    max_retries: int = 3,
) -> pd.DataFrame:
    params = build_params(
        start_date=start_date,
        end_date=end_date,
        offset=offset,
    )

    for attempt in range(1, max_retries + 1):
        try:
            response = session.get(
                API_URL,
                params=params,
                timeout=60,
            )

            response.raise_for_status()

            return pd.DataFrame(response.json())

        except requests.RequestException as error:
            print(f"Request failed (attempt {attempt}/{max_retries}): {error}")

            if attempt == max_retries:
                raise

            time.sleep(attempt * 2)

    return pd.DataFrame()


def save_page(
    df: pd.DataFrame,
    day: date,
    page_number: int,
) -> Path:
    day_directory = OUTPUT_DIR / f"date={day.isoformat()}"

    day_directory.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_file = day_directory / f"part-{page_number:04d}.parquet"

    df.to_parquet(
        output_file,
        index=False,
    )

    return output_file


def download_day(
    session: requests.Session,
    day: date,
) -> int:
    next_day = day + timedelta(days=1)

    offset = 0
    page_number = 0
    total_rows = 0

    print(f"\nDownloading {day}")

    while True:
        print(f"  Page {page_number} | offset={offset:,}")

        df = fetch_page(
            session=session,
            start_date=day,
            end_date=next_day,
            offset=offset,
        )

        if df.empty:
            break

        output_file = save_page(
            df=df,
            day=day,
            page_number=page_number,
        )

        rows = len(df)

        total_rows += rows

        print(f"    Saved {rows:,} rows -> {output_file}")

        if rows < PAGE_SIZE:
            break

        offset += PAGE_SIZE
        page_number += 1

    print(f"Finished {day}: {total_rows:,} rows")

    return total_rows


def main() -> None:
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    session = create_session()

    current_date = START_DATE
    grand_total = 0

    while current_date < END_DATE:
        rows = download_day(
            session=session,
            day=current_date,
        )

        grand_total += rows

        current_date += timedelta(days=1)

    print("\n" + "=" * 50)

    print(f"Download complete: {grand_total:,} rows")


if __name__ == "__main__":
    main()
