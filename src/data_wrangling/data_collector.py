import json
import time
from pathlib import Path

import openmeteo_requests
import pandas as pd
import requests_cache
from retry_requests import retry

from config import END_DATE, SARAH3_URL, SARAH3_VARIABLES, START_DATE, WEATHER_URL, WEATHER_VARIABLES

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data/raw"
COORDS_FILE = ROOT / "data/belgium_coordinates.json"


def get_client():
    # The cache avoids asking the API twice for the same thing
    cache_session = requests_cache.CachedSession(str(ROOT / ".cache"), expire_after=-1)
    return openmeteo_requests.Client(session=retry(cache_session, retries=5, backoff_factor=0.2))


def download_regions(client, regions, url, variables, folder, date_col, extra_params=None):
    folder.mkdir(parents=True, exist_ok=True)

    for region in regions:
        name = region["name"]
        file = folder / f"{name}.parquet"

        # We never overwrite: SARAH-3 values can change from one download to another
        if file.exists():
            print(f"{folder.name} - {name}: already there, skipped")
            continue

        print(f"{folder.name} - {name}: downloading ...")
        params = {
            "latitude": region["latitude"],
            "longitude": region["longitude"],
            "start_date": START_DATE,
            "end_date": END_DATE,
            "hourly": variables,
            "timezone": "UTC",
            **(extra_params or {}),
        }
        hourly = client.weather_api(url, params=params)[0].Hourly()

        df = pd.DataFrame({
            date_col: pd.date_range(
                start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
                end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
                freq=pd.Timedelta(seconds=hourly.Interval()),
                inclusive="left",
            ),
            # The API returns the variables in the order we asked for them
            **{var: hourly.Variables(i).ValuesAsNumpy() for i, var in enumerate(variables)},
        })
        df["region"] = name
        df.to_parquet(file)

        # Small break to stay within the API limits
        time.sleep(5)


def collect_data():
    with open(COORDS_FILE, encoding="utf-8") as f:
        regions = json.load(f)["regions"]

    client = get_client()
    download_regions(client, regions, WEATHER_URL, WEATHER_VARIABLES, RAW_DIR / "era5", "date")
    download_regions(client, regions, SARAH3_URL, SARAH3_VARIABLES, RAW_DIR / "sarah3", "datetime",
                     extra_params={"models": "eumetsat_sarah3"})
