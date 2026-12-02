"""
data_quality_checks.py
======================

Checks the NESO historic demand files for problems that a simple row count
would miss, so the Data section can report what was checked and what was found.

For every year it reports:
  rows / expected_rows   - half-hours present vs expected (46 or 50 on clock-change days)
  days_wrong_count       - dates whose number of settlement periods is not the expected 46/48/50
  duplicates             - repeated (date, settlement period) pairs
  missing_<col>          - blank values in ND, embedded wind, embedded solar
  nonpositive_ND         - ND values <= 0
  ND_min_GW / ND_max_GW  - range of ND (to spot impossible values)
  underlying_min/max_GW  - range of underlying demand
  flat_runs              - runs of 4+ identical ND values in a row (possible stuck or filled data)
  largest_change_GW      - largest half-hour change in ND (normal ramps, for reference)
  largest_spike_GW       - largest |ND_t - mean(ND_t-1, ND_t+1)|: how far one half-hour sits
                           from the average of its neighbours. ~0 on a steady ramp,
                           large for a one-off spike or dip
  spikes                 - half-hours where that spike size exceeds SPIKE_GW
  solar_at_night         - embedded solar > 50 MW between 22:00 and 03:00 local (should be ~0)

Input : NESO_CSV_data/demanddata_<year>.csv
Output: printed table + processed/data_quality_2009_2025.csv
        processed/data_quality_flagged_halfhours.csv (every flagged half-hour, to inspect)
        printed breakdown of the 2009-2019 spikes by time of day and month

Run:   python data_quality_checks.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent     # paths are relative to this script's folder
DATA_DIR = HERE / "NESO_CSV_data"          # input: NESO yearly CSVs
OUT_DIR = HERE / "processed"               # output: summary and flagged half-hours (tables, not figures)
YEARS = range(2009, 2026)

SPIKE_GW = 1.0         # a half-hour this far from the mean of its neighbours is flagged
FLAT_RUN = 4           # this many identical ND values in a row is flagged
NIGHT_SOLAR_MW = 50    # embedded solar above this at night is flagged


def periods_in_local_day(dates):
    """Expected settlement periods for each local date: 46 (spring), 48, or 50 (autumn)."""
    start = pd.DatetimeIndex(dates).tz_localize("Europe/London")
    end = (pd.DatetimeIndex(dates) + pd.Timedelta(days=1)).tz_localize("Europe/London")
    return ((end - start) / pd.Timedelta(minutes=30)).astype(int)


if not DATA_DIR.exists():
    raise FileNotFoundError(f"{DATA_DIR} not found - put the NESO yearly CSVs there")
OUT_DIR.mkdir(exist_ok=True)
summary, flagged = [], []

for year in YEARS:
    path = DATA_DIR / f"demanddata_{year}.csv"
    if not path.exists():
        print(f"{year}: file not found - skipped")
        continue
    df = pd.read_csv(path)
    df.columns = df.columns.str.upper()
    df["date"] = pd.to_datetime(df["SETTLEMENT_DATE"], format="mixed").dt.normalize()
    df = df.sort_values(["date", "SETTLEMENT_PERIOD"]).reset_index(drop=True)

    # expected half-hours, allowing for clock-change days
    all_dates = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    expected_per_day = pd.Series(periods_in_local_day(all_dates), index=all_dates)
    counts = df.groupby("date").size().reindex(all_dates, fill_value=0)
    days_wrong = counts[counts != expected_per_day]

    dup_mask = df.duplicated(["date", "SETTLEMENT_PERIOD"], keep=False)

    nd = df["ND"] / 1000
    wind = df["EMBEDDED_WIND_GENERATION"] / 1000
    solar = df["EMBEDDED_SOLAR_GENERATION"] / 1000
    underlying = nd + wind.fillna(0) + solar.fillna(0)

    # runs of identical ND values
    run_id = (df["ND"] != df["ND"].shift()).cumsum()
    run_len = df.groupby(run_id)["ND"].transform("size")
    flat_mask = run_len >= FLAT_RUN

    change = nd.diff().abs()
    # spike size: distance from the average of the half-hours either side.
    # A steady ramp sits halfway between its neighbours (~0); a spike does not.
    spike = (nd - (nd.shift(1) + nd.shift(-1)) / 2).abs()
    jump_mask = spike > SPIKE_GW
    period = df["SETTLEMENT_PERIOD"]
    night = (period >= 45) | (period <= 6)            # roughly 22:00-03:00 local
    night_solar_mask = night & (df["EMBEDDED_SOLAR_GENERATION"] > NIGHT_SOLAR_MW)

    summary.append({
        "year": year,
        "rows": len(df),
        "expected_rows": int(expected_per_day.sum()),
        "days_wrong_count": len(days_wrong),
        "duplicates": int(dup_mask.sum()),
        "missing_ND": int(df["ND"].isna().sum()),
        "missing_wind": int(df["EMBEDDED_WIND_GENERATION"].isna().sum()),
        "missing_solar": int(df["EMBEDDED_SOLAR_GENERATION"].isna().sum()),
        "nonpositive_ND": int((df["ND"] <= 0).sum()),
        "ND_min_GW": round(nd.min(), 2),
        "ND_max_GW": round(nd.max(), 2),
        "underlying_min_GW": round(underlying.min(), 2),
        "underlying_max_GW": round(underlying.max(), 2),
        "flat_runs": int(df.loc[flat_mask].groupby(run_id[flat_mask]).ngroups),
        "largest_change_GW": round(change.max(), 2),
        "largest_spike_GW": round(spike.max(), 2),
        "spikes": int(jump_mask.sum()),
        "solar_at_night": int(night_solar_mask.sum()),
    })

    for name, mask in [("duplicate", dup_mask), ("flat run", flat_mask),
                       (f"spike > {SPIKE_GW} GW", jump_mask), ("solar at night", night_solar_mask),
                       ("ND <= 0", df["ND"] <= 0), ("missing ND", df["ND"].isna())]:
        rows = df.loc[mask, ["date", "SETTLEMENT_PERIOD", "ND",
                             "EMBEDDED_WIND_GENERATION", "EMBEDDED_SOLAR_GENERATION"]].copy()
        rows["flag"] = name
        flagged.append(rows)
    for d, n in days_wrong.items():
        flagged.append(pd.DataFrame({"date": [d], "SETTLEMENT_PERIOD": [np.nan],
                                     "flag": [f"day has {n} periods, expected {expected_per_day[d]}"]}))

table = pd.DataFrame(summary).set_index("year")
pd.set_option("display.width", 200, "display.max_columns", 30)
print(table)
table.to_csv(OUT_DIR / "data_quality_2009_2025.csv")

flag_df = pd.concat(flagged, ignore_index=True) if flagged else pd.DataFrame()
flag_df.to_csv(OUT_DIR / "data_quality_flagged_halfhours.csv", index=False)

fit = table.loc[[y for y in table.index if y <= 2019]]
print("\n2009-2019 totals (the years the model is fitted on):")
for col in ["days_wrong_count", "duplicates", "missing_ND", "missing_wind", "missing_solar",
            "nonpositive_ND", "flat_runs", "spikes", "solar_at_night"]:
    print(f"  {col:18s} {int(fit[col].sum())}")
print(f"\nLargest half-hour change 2009-2019: {fit['largest_change_GW'].max():.2f} GW (normal ramps)")
print(f"Largest spike size 2009-2019:       {fit['largest_spike_GW'].max():.2f} GW")
print(f"\nSaved {OUT_DIR}/data_quality_2009_2025.csv and data_quality_flagged_halfhours.csv")

# ------------------------------------------- where and when do the spikes happen? (2009-2019)
# if spikes cluster at the same times every winter (e.g. 05:30, 07:00, the evening peak),
# they are real changes in the slope of demand, not data errors
spikes = flag_df[flag_df["flag"].astype(str).str.startswith("spike")
                 & (pd.to_datetime(flag_df["date"]).dt.year <= 2019)]
print("\nSpikes 2009-2019 by settlement period (1 = 00:00-00:30 local):")
print(spikes["SETTLEMENT_PERIOD"].value_counts().sort_index().to_string())
print("\nSpikes 2009-2019 by month:")
print(pd.to_datetime(spikes["date"]).dt.month.value_counts().sort_index().to_string())
