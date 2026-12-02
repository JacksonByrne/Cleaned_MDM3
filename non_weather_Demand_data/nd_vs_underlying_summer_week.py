"""
nd_vs_underlying_summer_week.py
===============================

Figure for the Data section: why we use UNDERLYING demand rather than
national demand (ND).

Plots the same mid-June week (Monday to Sunday) in two years side by side,
half-hourly, local time (BST):
    underlying demand = ND + embedded wind + embedded solar
    national demand (ND)
The hatched gap between them is embedded generation, which NESO cannot see
and which shows up as a FALL in ND.

2009 vs 2025: in 2009 there was almost no rooftop solar, so the gap is small
and mostly embedded wind. By 2025 it is large and mostly solar, which gives
ND a midday dip that consumers are not causing.

Readable in black and white: underlying demand is a solid dark line, ND a
dashed line, and the gap is hatched as well as shaded.

Input : NESO_CSV_data/demanddata_<year>.csv
Output: figures/nd_vs_underlying_summer_week.png and .pdf
        figures/nd_vs_underlying_largest_gap.csv
        (+ a printed summary of the gap, for the text)

Run:   python nd_vs_underlying_summer_week.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

# ------------------------------------------------------------------ settings
# paths are relative to THIS script's folder, so it works whichever folder
# the terminal is in
HERE = Path(__file__).resolve().parent
DATA_DIR_OPTIONS = [HERE / "NESO_CSV_data", HERE.parent / "NESO_CSV_data",
                    HERE / "NESO_CSV_data"]
OUT_DIR = HERE / "figures"

# (year, first Monday of the week). Mid-June: long days and strong sun (so
# embedded solar is near its maximum), little heating, no bank holidays,
# and before the school summer holidays.
WEEKS = [(2009, "2009-06-15"),
         (2025, "2025-06-16")]

# colours differ in lightness as well as hue, so they still separate in grey
COL_UNDERLYING = "#1f3b73"     # dark navy, solid line
COL_ND = "#d9822b"             # light orange, dashed line
COL_GAP = "#bdbdbd"            # grey fill + hatching

plt.rcParams.update({"font.size": 11, "axes.titlesize": 12,
                     "axes.labelsize": 11, "legend.fontsize": 10,
                     "hatch.color": "#6e6e6e", "hatch.linewidth": 0.6})


def find_data_dir():
    for d in DATA_DIR_OPTIONS:
        if d.exists():
            return d
    raise FileNotFoundError(f"NESO_CSV_data not found in any of {[str(d) for d in DATA_DIR_OPTIONS]}")


def load_week(data_dir, year, start):
    """Half-hourly ND and underlying demand (GW) for 7 days from `start`, local time."""
    df = pd.read_csv(data_dir / f"demanddata_{year}.csv")
    df.columns = df.columns.str.upper()                 # recent files differ in case
    df["date"] = pd.to_datetime(df["SETTLEMENT_DATE"], format="mixed").dt.normalize()
    # settlement period 1 starts at local midnight; no clock change in June
    df["time"] = df["date"] + pd.to_timedelta((df["SETTLEMENT_PERIOD"] - 1) * 30, unit="min")
    start = pd.Timestamp(start)
    week = df[(df["time"] >= start) & (df["time"] < start + pd.Timedelta(days=7))].copy()
    week["nd"] = week["ND"] / 1000
    # treat any blank embedded values as 0 (a safeguard; the quality checks found none)
    week["wind"] = week["EMBEDDED_WIND_GENERATION"].fillna(0) / 1000
    week["solar"] = week["EMBEDDED_SOLAR_GENERATION"].fillna(0) / 1000
    week["underlying"] = week["nd"] + week["wind"] + week["solar"]
    return week.sort_values("time").reset_index(drop=True)


data_dir = find_data_dir()
OUT_DIR.mkdir(exist_ok=True)
weeks = {year: load_week(data_dir, year, start) for year, start in WEEKS}

# ------------------------------------------------------------- summary numbers
print("Midday (11:00-15:00) gap between underlying demand and ND, weekdays:")
for year, w in weeks.items():
    weekday_noon = w[(w["time"].dt.dayofweek < 5) & w["time"].dt.hour.between(11, 14)]
    gap = weekday_noon["underlying"] - weekday_noon["nd"]
    print(f"  {year}: mean gap {gap.mean():.2f} GW "
          f"(embedded solar {weekday_noon['solar'].mean():.2f} GW, "
          f"wind {weekday_noon['wind'].mean():.2f} GW), "
          f"= {100 * gap.mean() / weekday_noon['underlying'].mean():.1f}% of underlying demand")

# ------------------------------------------------------------------ figure
ymin = min(w["nd"].min() for w in weeks.values())
ymax = max(w["underlying"].max() for w in weeks.values())
fig, axes = plt.subplots(1, len(weeks), figsize=(12, 4.8), sharey=True)
for ax, (year, w) in zip(axes, weeks.items()):
    ax.fill_between(w["time"], w["nd"], w["underlying"], facecolor=COL_GAP, alpha=0.6,
                    hatch="///", edgecolor="#6e6e6e", linewidth=0,
                    label="Embedded wind + solar (gap)")
    ax.plot(w["time"], w["underlying"], color=COL_UNDERLYING, lw=2.0, ls="-",
            label="Underlying demand")
    ax.plot(w["time"], w["nd"], color=COL_ND, lw=2.0, ls=(0, (5, 2)),
            label="National demand (ND)")

    start = w["time"].iloc[0].normalize()
    end = start + pd.Timedelta(days=7)
    ax.set_xlim(start, end)
    # major ticks at each midnight (unlabelled grid lines); day names at midday
    ax.xaxis.set_major_locator(mdates.DayLocator())                 # midnights
    ax.xaxis.set_major_formatter(mdates.DateFormatter("0"))
    ax.xaxis.set_minor_locator(mdates.HourLocator(byhour=12))       # middays
    ax.xaxis.set_minor_formatter(mdates.DateFormatter("12\n%a %d"))
    ax.tick_params(axis="x", which="major", length=6, labelsize=9, pad=5)
    ax.tick_params(axis="x", which="minor", length=3, labelsize=9, pad=5)
    ax.set_title(f"{start:%d} - {end - pd.Timedelta(days=1):%d %B %Y}")

    ax.set_ylim(ymin - 1, ymax + 1)
    ax.grid(axis="y", color="#d9d9d9", lw=0.8)
    ax.grid(axis="x", which="major", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
axes[0].set_ylabel("Demand (GW)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False)
fig.supxlabel("Hour of day (BST; 0 = midnight, 12 = midday) and day of the week", fontsize=11)
fig.tight_layout(rect=(0, 0.01, 1, 0.9), w_pad=4)
for ext in ("png", "pdf"):
    fig.savefig(OUT_DIR / f"nd_vs_underlying_summer_week.{ext}", dpi=200, bbox_inches="tight")
print(f"Saved {OUT_DIR}/nd_vs_underlying_summer_week.png and .pdf")
plt.show()
