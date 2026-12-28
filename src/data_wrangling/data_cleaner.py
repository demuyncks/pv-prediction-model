from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data/raw"
CLEAN_DIR = ROOT / "data/clean"

ELIA_COLUMNS = {
    "Datetime": "datetime",
    "Resolution code": "resolution_code",
    "Region": "region",
    "Measured & Upscaled": "measured_and_upscaled",
    "Most recent forecast": "most_recent_fc",
    "Most recent P10": "most_recent_p10",
    "Most recent P90": "most_recent_p90",
    "Day Ahead 11AM forecast": "day_ahead_11am_fc",
    "Day Ahead 11AM P10": "day_ahead_11am_p10",
    "Day Ahead 11AM P90": "day_ahead_11am_p90",
    "Day-ahead 6PM forecast": "day_ahead_6pm_fc",
    "Day-ahead 6PM P10": "day_ahead_6pm_p10",
    "Day-ahead 6PM P90": "day_ahead_6pm_p90",
    "Week-ahead forecast": "week_ahead_fc",
    "Week-ahead P10": "week_ahead_p10",
    "Week-ahead P90": "week_ahead_p90",
    "Monitored capacity": "monitored_capacity",
    "Load factor": "load_factor",
}


def clean_elia():
    file = RAW_DIR / "ods032.csv"
    if not file.exists():
        raise SystemExit(f"{file} is missing: export it by hand from Elia (link in the README)")

    full = pd.read_csv(file, sep=";").rename(columns=ELIA_COLUMNS)

    # The model only needs the production, the capacity and their ratio
    data = full[["datetime", "region", "measured_and_upscaled", "monitored_capacity", "load_factor"]].copy()
    data["datetime"] = pd.to_datetime(data["datetime"], utc=True)

    data.sort_values("datetime").to_csv(CLEAN_DIR / "elia_pv_measures.csv")
    full.sort_values("datetime").to_csv(CLEAN_DIR / "elia_full.csv")


def merge_regions(source):
    # One raw file per region, put together into a single one
    files = sorted((RAW_DIR / source).glob("*.parquet"))
    if not files:
        raise SystemExit(f"No {source} files in {RAW_DIR / source}: run main.py with --download")

    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df.to_parquet(CLEAN_DIR / f"{source}_all_regions.parquet")


def clean_data():
    CLEAN_DIR.mkdir(parents=True, exist_ok=True)
    clean_elia()
    merge_regions("era5")
    merge_regions("sarah3")
