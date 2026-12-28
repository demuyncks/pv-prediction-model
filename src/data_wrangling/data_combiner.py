from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CLEAN_DIR = ROOT / "data/clean"
OUTPUT_FILE = ROOT / "data/combined/pv_pred_data.csv"


def load_elia_hourly():
    elia = pd.read_csv(CLEAN_DIR / "elia_pv_measures.csv", index_col=0)
    elia["datetime"] = pd.to_datetime(elia["datetime"])

    # From 15 min to 1h (careful: .agg({...}) mixes up the rows here, .mean() doesn't)
    hourly = elia.groupby("region").resample("1h", on="datetime")[["measured_and_upscaled", "monitored_capacity"]].mean()

    # Brussels goes up to 150% in March 2022, which makes no sense, so we cap at 100%
    hourly["load_factor"] = (hourly["measured_and_upscaled"] / hourly["monitored_capacity"]).clip(upper=1.0)
    return hourly.reset_index()


def load_weather():
    return pd.read_parquet(CLEAN_DIR / "era5_all_regions.parquet").rename(columns={"date": "datetime"})


def load_radiation():
    radiation = pd.read_parquet(CLEAN_DIR / "sarah3_all_regions.parquet")

    # Open-Meteo gives the mean of the past hour, Elia labels the hour by its start
    radiation["datetime"] = radiation["datetime"] - pd.Timedelta(hours=1)
    return radiation


def combine_data():
    keys = ["datetime", "region"]
    full_dataset = (
        load_elia_hourly()
        .merge(load_weather(), on=keys, how="left")
        .merge(load_radiation(), on=keys, how="left")
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    full_dataset.to_csv(OUTPUT_FILE, index=False)
    print(f"{len(full_dataset)} rows saved in {OUTPUT_FILE}")
