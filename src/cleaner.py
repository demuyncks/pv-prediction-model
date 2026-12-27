#00 - Imports
import pandas as pd

#01 - Load Data & Rename col

initial_data=pd.read_csv("data/raw/ods032.csv",sep=';')

initial_data.rename(columns={'Datetime':'datetime',
                             'Resolution code':'resolution_code',
                             'Region': 'region',
                             'Measured & Upscaled':'measured_and_upscaled',
                             'Most recent forecast':'most_recent_fc',
                             'Most recent P10':'most_recent_p10',
                             'Most recent P90':'most_recent_p90',
                             'Day Ahead 11AM forecast':'day_ahead_11am_fc',
                             'Day Ahead 11AM P10':'day_ahead_11am_p10',
                             'Day Ahead 11AM P90':'day_ahead_11am_p90',
                             'Day-ahead 6PM forecast':'day_ahead_6pm_fc',
                             'Day-ahead 6PM P10':'day_ahead_6pm_p10',
                             'Day-ahead 6PM P90':'day_ahead_6pm_p90',
                             'Week-ahead forecast':'week_ahead_fc',
                             'Week-ahead P10':'week_ahead_p10',
                             'Week-ahead P90':'week_ahead_p90',
                             'Monitored capacity':'monitored_capacity',
                             'Load factor':'load_factor',
                             },inplace=True)

#02 - Select columns & order by time

data=initial_data[["datetime","region","measured_and_upscaled","monitored_capacity","load_factor"]].copy()
initial_data=initial_data.sort_values('datetime')
data['datetime'] = pd.to_datetime(data['datetime'],utc=True)
data=data.sort_values('datetime')

#03 - Save .csv

data.to_csv('data/clean/elia_pv_measures.csv')
initial_data.to_csv('data/clean/elia_full.csv')
