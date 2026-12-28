# pv-prediction-model

Photovoltaic production in Belgium and the impact of temperature on it.

## Data sources

- **PV production:** [Elia Open Data, dataset ods032](https://opendata.elia.be/explore/dataset/ods032/)
- **Weather:** [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api)
- **Solar radiation:** EUMETSAT SARAH-3, via the [Open-Meteo Satellite Radiation API](https://open-meteo.com/en/docs/satellite-radiation-api)

## Installation

Requires Python 3.12.

```
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Building the dataset

```
python src/main.py              # uses the data already in data/raw
python src/main.py --download   # downloads the missing weather and radiation files first
```

Existing files are never overwritten by `--download`. The Elia file has to be exported by hand to `data/raw/ods032.csv`.

The result is `data/combined/pv_pred_data.csv`: one row per hour and per region.

- `src/main.py`: runs everything
- `src/config.py`: API URLs, variables and dates to download
- `src/data_wrangling/data_collector.py`: downloads the weather and SARAH-3 data
- `src/data_wrangling/data_cleaner.py`: cleans the Elia file and merges the regional files
- `src/data_wrangling/data_combiner.py`: hourly averages, one-hour shift of the radiation and final merge
