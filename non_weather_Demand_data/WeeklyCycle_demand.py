"""
Weekly demand patterns in GB electricity demand, 2016.

What this script does
1. Loads the 2-hourly 2016 demand table (processed/demand_2016_2h.csv).
2. Averages it to one value per day.
3. Removes the seasonal level by dividing each day by the centred 7-day average,
   so each value means "how this day compares with the days around it".
4. Plots:
   - one box plot of the weekly pattern for the whole year   (Figure 17a)
   - a 2x2 grid of box plots, one per season                  (Figure 22)
5. Prints the whole-year median for each weekday (Table 1: Sat about -8%, Sun about -10%)
   and saves a table of the median ratio for each day in each season.

Outputs:
   figures/weekly_pattern_2016_year.png
   figures/weekly_pattern_2016_seasons.png
   processed/weekly_pattern_2016_summary.csv
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# ------------------------------------------------------------------ settings
HERE = Path(__file__).resolve().parent          # paths are relative to this script's folder
IN_FILE = HERE / "processed" / "demand_2016_2h.csv"
OUT_DIR = HERE / "processed"                     # tables
FIG_DIR = HERE / "figures"                       # plots
FIG_DIR.mkdir(exist_ok=True)
DEMAND_COL = "underlying_MW"     # change to "ND_MW" to repeat the analysis on national demand

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SEASON_MAP = {12: "Winter", 1: "Winter", 2: "Winter",
              3: "Spring", 4: "Spring", 5: "Spring",
              6: "Summer", 7: "Summer", 8: "Summer",
              9: "Autumn", 10: "Autumn", 11: "Autumn"}
SEASON_ORDER = ["Winter", "Spring", "Summer", "Autumn"]

# --------------------------------------------------------------- load data
df = pd.read_csv(IN_FILE, parse_dates=["datetime_local"])

# One value per day: the average demand (MW) over that day's 2-hour blocks
daily = df.groupby(df["datetime_local"].dt.date)[DEMAND_COL].mean()
daily.index = pd.to_datetime(daily.index)

# ------------------------------------------------ remove the seasonal level
# Centred 7-day window = 3 days before, the day itself, 3 days after.
# Every 7-day window has exactly one of each weekday, so weekends don't bias it.
weekly_avg = daily.rolling(7, center=True).mean()
relative = (daily / weekly_avg).dropna()   # first/last 3 days have no full window

seasons = relative.index.month.map(SEASON_MAP)


def weekday_groups(series):
    """Split a daily series into 7 lists, Monday first, for a box plot."""
    return [series[series.index.dayofweek == d].values for d in range(7)]


def draw_box(ax, series, title):
    ax.boxplot(weekday_groups(series))
    ax.set_xticks(range(1, 8), DAYS)
    ax.axhline(1, color="grey", linestyle="--", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel("Day of the week")
    ax.set_ylabel("Daily mean demand ÷ centred 7-day mean")


label = "underlying demand" if DEMAND_COL == "underlying_MW" else "national demand (ND)"

# ------------------------------------------------------ plot 1: whole year
fig, ax = plt.subplots(figsize=(6.5, 4.2))
draw_box(ax, relative, f"Weekly pattern in GB {label}, 2016")
plt.tight_layout()
plt.savefig(FIG_DIR / "weekly_pattern_2016_year.png", dpi=150)

# ------------------------------------------------ plot 2: one per season
fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharey=True)
for ax, season in zip(axes.flat, SEASON_ORDER):
    draw_box(ax, relative[seasons == season], f"{season} 2016")
fig.suptitle(f"Weekly pattern in GB {label} by season, 2016")
plt.tight_layout()
plt.savefig(FIG_DIR / "weekly_pattern_2016_seasons.png", dpi=150)

# ------------------------------------------------- whole-year weekday medians
# Table 1: Saturday about 8% and Sunday about 10% below their 7-day mean in 2016
year_median = relative.groupby(relative.index.dayofweek).median()
year_median.index = DAYS
print("\nWhole-year median, % difference from the 7-day mean (2016):")
print(((year_median - 1) * 100).round(1).to_string())

# ------------------------------------------------------- summary table
summary = (relative.groupby([seasons, relative.index.dayofweek]).median()
                   .unstack()
                   .reindex(SEASON_ORDER)
                   .round(3))
summary.columns = DAYS
summary.index.name = "season"

# Number of days behind each season's boxes (useful to quote as a limitation)
counts = relative.groupby(seasons).size().reindex(SEASON_ORDER)

print("\nMedian demand relative to 7-day average (1 = typical day that week):")
print(summary)
print("\nNumber of days per season:")
print(counts)

summary.to_csv(OUT_DIR / "weekly_pattern_2016_summary.csv")
print(f"\nSaved plots to {FIG_DIR} and summary table to {OUT_DIR}")

plt.show()