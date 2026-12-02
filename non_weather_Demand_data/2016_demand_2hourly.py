"""
2016_demand_2hourly.py
======================

GB electricity demand for 2016 in 2-hour blocks of UK local time.

Each row = one 2-hour local block (00:00, 02:00, ... 22:00) = the mean of its half-hours
(4 normally; 2 or 6 in one block on the clock-change days).

Used by: WeeklyCycle_demand.py (Figures 17a and 22) and the 2016 daily-shape figures.

Input : NESO_CSV_data/demanddata_2016.csv
Output: processed/demand_2016_2h.csv
"""

from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent     # paths are relative to this script's folder
DATA_DIR = HERE / "NESO_CSV_data"          # folder with the NESO yearly CSVs
OUT_DIR = HERE / "processed"               # folder for cleaned outputs
OUT_DIR.mkdir(exist_ok=True)

# load 2016
df = pd.read_csv(DATA_DIR / "demanddata_2016.csv")
df["date"] = pd.to_datetime(df["SETTLEMENT_DATE"], format="mixed")

# build proper timestamps: settlement period 1 starts at local midnight;
# going via UTC handles the clock-change days correctly
midnight_utc = df["date"].dt.tz_localize("Europe/London").dt.tz_convert("UTC")
df["time_utc"] = midnight_utc + pd.to_timedelta((df["SETTLEMENT_PERIOD"] - 1) * 30, unit="min")
df["time_local"] = df["time_utc"].dt.tz_convert("Europe/London")

# underlying demand = ND + embedded wind + embedded solar (Equation 1)
df["underlying"] = (df["ND"]
                    + df["EMBEDDED_WIND_GENERATION"]
                    + df["EMBEDDED_SOLAR_GENERATION"])

# group into 2-hour blocks of the local clock, so every day has blocks at 00, 02, ... 22
df["local_date"] = df["time_local"].dt.date
df["block_hour"] = (df["time_local"].dt.hour // 2) * 2

cols = ["ND", "underlying", "EMBEDDED_SOLAR_GENERATION", "EMBEDDED_WIND_GENERATION"]
two_hourly = (df.groupby(["local_date", "block_hour"])[cols].mean()                      # mean of the block
                .join(df.groupby(["local_date", "block_hour"]).size().rename("n_halfhours"))
                .reset_index())

two_hourly["datetime_local"] = (pd.to_datetime(two_hourly["local_date"])
                                + pd.to_timedelta(two_hourly["block_hour"], unit="h"))

# clearer column names with units
two_hourly = two_hourly.rename(columns={
    "ND": "ND_MW",
    "underlying": "underlying_MW",
    "EMBEDDED_SOLAR_GENERATION": "embedded_solar_MW",
    "EMBEDDED_WIND_GENERATION": "embedded_wind_MW",
})
two_hourly = two_hourly[["datetime_local", "ND_MW", "underlying_MW",
                         "embedded_solar_MW", "embedded_wind_MW", "n_halfhours"]]

# sanity checks
print("Rows:", len(two_hourly), "(expect 366 days x 12 = 4392 for 2016)")
print("Blocks without 4 half-hours (should only be the two clock-change days):")
print(two_hourly[two_hourly["n_halfhours"] != 4])

# save CSV
csv_path = OUT_DIR / "demand_2016_2h.csv"
two_hourly.to_csv(csv_path, index=False)
print("Saved", csv_path)
