# merge_csvs.py
import pandas as pd

weather = pd.read_csv("weather_and_demand_2009_19.csv")
demand = pd.read_csv("demand_components.csv")

# Put both timestamps in the same format (UTC) so the rows line up
weather["time_utc"] = pd.to_datetime(weather["hour_utc"], utc=True)
demand["time_utc"] = pd.to_datetime(demand["time_utc"], utc=True)

cols = ["time_utc", "temperature_2m_air", "wind_speed_10m",
        "precipitation_mm", "dewpoint_2m_temp", "HDD15.5"]
merged = weather[cols].merge(demand[["time_utc", "underlying_demand_GW"]],
                             on="time_utc", how="inner")

print(len(weather), len(demand), len(merged))   # should all be 96408
merged.to_csv("merged_weather_demand.csv", index=False)