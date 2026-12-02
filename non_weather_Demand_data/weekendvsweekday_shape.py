"""
Daily demand shape: weekdays vs Saturdays vs Sundays, GB 2016.

What this script does
1. Loads the 2-hourly 2016 demand table (processed/demand_2016_2h.csv, made by 2016_demand_2hourly.py).
2. Labels each day as Weekday, Saturday or Sunday.
   Bank holidays are taken out of the weekday group, because they behave like
   weekend days and would drag the weekday line down.
3. Averages demand at each 2-hour block (00:00, 02:00 ... 22:00) for each day type.
4. Plots:
   - one chart for the whole year
   - a 2x2 grid, one chart per season (same y-axis so they can be compared)   (Figure 23)
   - weekdays only, winter vs summer                                           (Figure 17d)
5. Prints the winter weekday peak (Table 1: about 47 GW at 16:00) and saves a table of
   the averages, plus the weekday-weekend gap at each time.

Outputs:
   figures/daily_shape_2016_year.png
   figures/daily_shape_2016_seasons.png
   figures/daily_shape_2016_winter_summer.png and .pdf
   processed/daily_shape_2016_summary.csv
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
DEMAND_COL = "underlying_MW"     # change to "ND_MW" to repeat on national demand

# England and Wales bank holidays in 2016 (Boxing Day was Mon 26 Dec,
# with the Christmas Day substitute on Tue 27 Dec)
BANK_HOLIDAYS_2016 = pd.to_datetime([
    "2016-01-01", "2016-03-25", "2016-03-28", "2016-05-02",
    "2016-05-30", "2016-08-29", "2016-12-26", "2016-12-27",
])

SEASON_MAP = {12: "Winter", 1: "Winter", 2: "Winter",
              3: "Spring", 4: "Spring", 5: "Spring",
              6: "Summer", 7: "Summer", 8: "Summer",
              9: "Autumn", 10: "Autumn", 11: "Autumn"}
SEASON_ORDER = ["Winter", "Spring", "Summer", "Autumn"]

# Colour + line style per day type (style as well as colour, so the lines
# can be told apart by colour-blind readers and in black-and-white print)
STYLES = {
    "Weekday":  {"color": "#2a78d6", "linestyle": "-",  "marker": "o"},
    "Saturday": {"color": "#eb6834", "linestyle": "--", "marker": "s"},
    "Sunday":   {"color": "#1baf7a", "linestyle": ":",  "marker": "^"},
}
DAY_TYPES = list(STYLES)

# --------------------------------------------------------------- load data
df = pd.read_csv(IN_FILE, parse_dates=["datetime_local"])
df["date"] = df["datetime_local"].dt.normalize()
df["hour"] = df["datetime_local"].dt.hour
df["season"] = df["datetime_local"].dt.month.map(SEASON_MAP)
df["GW"] = df[DEMAND_COL] / 1000

# ------------------------------------------------------- label day types
dow = df["datetime_local"].dt.dayofweek
df["day_type"] = "Weekday"
df.loc[dow == 5, "day_type"] = "Saturday"
df.loc[dow == 6, "day_type"] = "Sunday"

is_holiday = df["date"].isin(BANK_HOLIDAYS_2016)
df = df[~(is_holiday & (df["day_type"] == "Weekday"))]   # drop weekday bank holidays

# ----------------------------------------------- average by time of day
def daily_profile(data):
    """Average GW at each 2-hour block for each day type (rows = hour)."""
    return (data.groupby(["hour", "day_type"])["GW"].mean()
                .unstack()[DAY_TYPES])


def draw_profile(ax, profile, title):
    for day_type in DAY_TYPES:
        ax.plot(profile.index, profile[day_type], linewidth=2, markersize=5,
                label=day_type, **STYLES[day_type])
    ax.set_title(title)
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}:00" for h in range(0, 24, 2)],
                  rotation=45)
    ax.set_xlabel("Start of 2-hour block (UK local time)")
    ax.set_ylabel("Average demand (GW)")
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


label = "underlying demand" if DEMAND_COL == "underlying_MW" else "national demand (ND)"

# ------------------------------------------------------ plot 1: whole year
year_profile = daily_profile(df)

fig, ax = plt.subplots(figsize=(10, 5.5))
draw_profile(ax, year_profile, f"Daily shape of GB {label}, 2016")
ax.legend(loc="upper left", frameon=False)
plt.tight_layout()
plt.savefig(FIG_DIR / "daily_shape_2016_year.png", dpi=150)

# ------------------------------------------------ plot 2: one per season
fig, axes = plt.subplots(2, 2, figsize=(13, 9.5), sharey=True)
season_profiles = {}
for ax, season in zip(axes.flat, SEASON_ORDER):
    season_profiles[season] = daily_profile(df[df["season"] == season])
    draw_profile(ax, season_profiles[season], f"{season} 2016")
fig.suptitle(f"Daily shape of GB {label} by season, 2016 (bank holidays excluded)")
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False,
           bbox_to_anchor=(0.5, 0.955))
plt.tight_layout(rect=(0, 0, 1, 0.93))
plt.savefig(FIG_DIR / "daily_shape_2016_seasons.png", dpi=150)

# ------------------------------------- plot 3: winter vs summer, weekdays only
fig, ax = plt.subplots(figsize=(6.5, 4.2))
for season, style in [("Winter", {"color": "#1f3b73", "linestyle": "-",  "marker": "o"}),
                      ("Summer", {"color": "#d9822b", "linestyle": "--", "marker": "s"})]:
    prof = season_profiles[season]["Weekday"]
    ax.plot(prof.index, prof, linewidth=2.2, markersize=6,
            label=f"{season} weekdays", **style)
ax.set_xlim(0, 22)
ax.set_xticks(range(0, 24, 4), [f"{h:02d}:00" for h in range(0, 24, 4)], fontsize=11)
ax.tick_params(axis="y", labelsize=11)
ax.set_xlabel("Start of 2-hour block (UK local time)", fontsize=12)
ax.set_ylabel("Average demand (GW)", fontsize=12)
ax.set_title("Weekday daily shape, winter vs summer 2016", fontsize=12)
ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
ax.set_axisbelow(True)
for side in ("top", "right"):
    ax.spines[side].set_visible(False)
ax.legend(frameon=False, fontsize=11)
plt.tight_layout()
plt.savefig(FIG_DIR / "daily_shape_2016_winter_summer.png", dpi=200)
plt.savefig(FIG_DIR / "daily_shape_2016_winter_summer.pdf", bbox_inches="tight")

# --------------------------------------------------------- summary table
rows = []
for season, prof in [("Whole year", year_profile)] + list(season_profiles.items()):
    out = prof.round(2).copy()
    out["Sat gap %"] = ((prof["Saturday"] / prof["Weekday"] - 1) * 100).round(1)
    out["Sun gap %"] = ((prof["Sunday"] / prof["Weekday"] - 1) * 100).round(1)
    out.insert(0, "season", season)
    rows.append(out)
summary = pd.concat(rows).reset_index()
summary["hour"] = summary["hour"].map(lambda h: f"{h:02d}:00")

print("\nAverage demand (GW) by time of day, whole year 2016:")
print(summary[summary["season"] == "Whole year"].drop(columns="season").to_string(index=False))

print("\nWhere the weekday-weekend gap is biggest (whole year):")
year = summary[summary["season"] == "Whole year"]
print("  Saturday:", year.loc[year["Sat gap %"].idxmin(), ["hour", "Sat gap %"]].to_dict())
print("  Sunday:  ", year.loc[year["Sun gap %"].idxmin(), ["hour", "Sun gap %"]].to_dict())

# winter weekday evening peak (Table 1: about 47 GW in the 16:00-18:00 block)
winter_wd = season_profiles["Winter"]["Weekday"]
print(f"\nWinter weekday peak: {winter_wd.max():.1f} GW in the {winter_wd.idxmax():02d}:00 block")

summary.to_csv(OUT_DIR / "daily_shape_2016_summary.csv", index=False)
print(f"\nSaved plots to {FIG_DIR} and summary table to {OUT_DIR}")

plt.show()