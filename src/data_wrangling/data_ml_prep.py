from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
INPUT_FILE = ROOT / "data/combined/pv_pred_data.csv"
ML_DIR = ROOT / "data/ml"

AREAS = {
    "provinces": ["Antwerp", "Brussels", "East-Flanders", "Flemish-Brabant", "Hainaut", "Limburg", "Liège",
                  "Luxembourg", "Namur", "Walloon-Brabant", "West-Flanders"],
    "regions": ["Brussels", "Flanders", "Wallonia"],
    "country": ["Belgium"],
}

TARGET = "load_factor"
RADIATION = ["direct_radiation", "diffuse_radiation", "direct_normal_irradiance"]
FEATURES = RADIATION + ["temperature_2m", "cloud_cover", "wind_speed_10m", "snowfall", "snow_depth"]

# Last year (July 2025 - June 2026), only used for the final test
TEST_YEAR = 2025


def prepare_data(area):
    data = pd.read_csv(INPUT_FILE, parse_dates=["datetime"])
    data = data[data["region"].isin(AREAS[area])]

    # Daytime only: at least one of the radiations is not 0
    data = data.dropna(subset=RADIATION)
    data = data[(data[RADIATION] != 0).any(axis=1)]

    # Years go from July to June (2020 = July 2020 to June 2021), the last days of July 2026 go with the test year
    date = data["datetime"]
    data["year"] = (date.dt.year - (date.dt.month < 7)).clip(upper=TEST_YEAR)

    # datetime, region and year are there to split and check the data, not to train on
    data = data[["datetime", "region", "year"] + FEATURES + [TARGET]].reset_index(drop=True)

    train = data[data["year"] < TEST_YEAR].reset_index(drop=True)
    test = data[data["year"] == TEST_YEAR].reset_index(drop=True)
    return train, test


def choose_area():
    names = list(AREAS)
    print("Which areas do you want?")
    for i, name in enumerate(names, start=1):
        print(f"  {i}. {name} ({', '.join(AREAS[name])})")

    # Ask again until the answer is one of the numbers
    choices = [str(i) for i in range(1, len(names) + 1)]
    while (answer := input(f"Your choice ({'/'.join(choices)}): ").strip()) not in choices:
        print("Please type one of the numbers")
    return names[int(answer) - 1]


def main():
    area = choose_area()
    train, test = prepare_data(area)

    ML_DIR.mkdir(parents=True, exist_ok=True)
    for name, df in [("train", train), ("test", test)]:
        file = ML_DIR / f"{area}_{name}.parquet"
        df.to_parquet(file)
        print(f"{name}: {len(df)} rows, {df['datetime'].min():%Y-%m-%d} to {df['datetime'].max():%Y-%m-%d}, saved in {file}")


if __name__ == "__main__":
    main()
