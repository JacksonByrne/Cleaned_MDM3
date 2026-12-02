"""
Hourly GB demand and embedded generation in UTC, 2009-2019, ready to merge with ERA5.

Each row = one UTC hour = the average of the two NESO half-hours in that hour.
UTC has no clock changes, so every hour should have exactly 2 half-hours.

Columns:
  hour_utc, datetime_local     - the hour in UTC and in UK local time
  ND_MW                        - national demand as NESO measures it
  underlying_MW                - ND + embedded wind + embedded solar
  embedded_wind_MW / _solar_MW - estimated generation hidden from NESO
  embedded_wind_cap_MW / embedded_solar_cap_MW - estimated installed capacity
  n_halfhours                  - should always be 2

Output: processed/demand_2009_2019_1h_utc.csv
"""

import pandas as pd
from pathlib import Path

# ------------------------------------------------------------------ settings
# folders are found relative to this script, so it runs from any working directory
BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "NESO_CSV_data"   # input: the NESO yearly CSVs (demanddata_2009.csv, ...)
OUT_DIR = BASE / "processed"        # output folder, created if it does not exist
OUT_DIR.mkdir(exist_ok=True)
YEARS = range(2009, 2020)           # 2009 to 2019 inclusive (range stops before 2020)

# the only NESO columns we need: date, half-hour number, demand and embedded generation
KEEP = ["SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "ND",
        "EMBEDDED_WIND_GENERATION", "EMBEDDED_SOLAR_GENERATION",
        "EMBEDDED_WIND_CAPACITY", "EMBEDDED_SOLAR_CAPACITY"]

# ------------------------------------------------------------- load years
frames = []                                                  # one table per year, joined below
for y in YEARS:
    f = DATA_DIR / f"demanddata_{y}.csv"                     # e.g. NESO_CSV_data/demanddata_2016.csv
    year_df = pd.read_csv(f, usecols=lambda c: c in KEEP)    # read only the KEEP columns (skips any that are missing)
    print(f.name, year_df.shape)                             # rows x columns per year, as a quick check
    frames.append(year_df)
df = pd.concat(frames, ignore_index=True)                    # stack all years into one table

# ------------------------------------------------- build proper timestamps
# NESO's date format changes between years, so let pandas work out each one ("mixed" needs pandas >= 2.0)
df["date"] = pd.to_datetime(df["SETTLEMENT_DATE"], format="mixed")
# settlement periods follow UK local time: take each date's local midnight and convert it to UTC
midnight_utc = df["date"].dt.tz_localize("Europe/London").dt.tz_convert("UTC")
# period 1 starts at local midnight, period 2 is 30 min later, ... so add (period - 1) x 30 minutes.
# On clock-change days (46 or 50 periods) this still gives the correct UTC time for every half-hour.
df["time_utc"] = midnight_utc + pd.to_timedelta((df["SETTLEMENT_PERIOD"] - 1) * 30, unit="min")

# underlying demand = what NESO sees (ND) + embedded wind and solar that it cannot see (Equation 1)
df["underlying"] = (df["ND"]
                    + df["EMBEDDED_WIND_GENERATION"]
                    + df["EMBEDDED_SOLAR_GENERATION"])

# ------------------------------------------------ group into UTC hours
df["hour_utc"] = df["time_utc"].dt.floor("h")                # e.g. 13:00 and 13:30 both become 13:00
cols = [c for c in ["ND", "underlying", "EMBEDDED_WIND_GENERATION", "EMBEDDED_SOLAR_GENERATION",
                    "EMBEDDED_WIND_CAPACITY", "EMBEDDED_SOLAR_CAPACITY"] if c in df.columns]
hourly = (df.groupby("hour_utc")[cols].mean()                # hourly value = mean of the two half-hours
            .join(df.groupby("hour_utc").size().rename("n_halfhours"))   # count half-hours in each hour
            .reset_index())
hourly["datetime_local"] = hourly["hour_utc"].dt.tz_convert("Europe/London")   # UK clock time, for reference

# give the columns clearer names with units
hourly = hourly.rename(columns={
    "ND": "ND_MW",
    "underlying": "underlying_MW",
    "EMBEDDED_WIND_GENERATION": "embedded_wind_MW",
    "EMBEDDED_SOLAR_GENERATION": "embedded_solar_MW",
    "EMBEDDED_WIND_CAPACITY": "embedded_wind_cap_MW",
    "EMBEDDED_SOLAR_CAPACITY": "embedded_solar_cap_MW",
})
front = ["hour_utc", "datetime_local"]                       # put the two time columns first
hourly = hourly[front + [c for c in hourly.columns if c not in front]]

# ------------------------------------------------------------ sanity checks
# number of hours from 1 Jan 2009 to 1 Jan 2020 = 4,017 days x 24 = 96,408
expected = int((pd.Timestamp(f"{YEARS[-1] + 1}-01-01") - pd.Timestamp(f"{YEARS[0]}-01-01"))
               / pd.Timedelta(hours=1))
print("\nRows:", len(hourly), f"(expect {expected} = every hour from 2009 to 2019)")
# every UTC hour should contain exactly 2 half-hours; anything else means missing,
# duplicated or misread dates (e.g. day and month swapped)
bad = hourly[hourly["n_halfhours"] != 2]
print("Hours without exactly 2 half-hours:", len(bad))
if len(bad):
    print(bad.head(10))                                      # show the first few problem hours
print("Missing values per column:")
print(hourly.isna().sum())                                   # blanks per column (should be 0)

# mean embedded wind and solar for each year, to see how much NESO cannot see
print("\nAverage embedded generation by year (MW):")
by_year = hourly.groupby(hourly["datetime_local"].dt.year)[["embedded_wind_MW", "embedded_solar_MW"]]
print(by_year.mean().round(0))

# --------------------------------------------------------------- save CSV
csv_path = OUT_DIR / "demand_2009_2019_1h_utc.csv"           # read by Non-weather-demand_v2.ipynb
hourly.to_csv(csv_path, index=False)
print("\nSaved", csv_path)
