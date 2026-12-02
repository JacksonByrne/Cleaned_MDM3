"""
baseline_checks.py
==================

Evidence for two of the non-weather model terms (Table 1, Appendix A.2):

  1. Overnight minimum (2016)   -> the overnight minimum stays a constant share of the daily
                                   mean in every month, so calendar effects act as percentages
                                   and the model is fitted to log demand.           (Figure 21)
  2. Summer weekday dip         -> weekday demand by ISO week relative to that year's June
                                   weekday average, median of 2009-2019: lowest in week 31,
                                   which justifies the summer-holiday dummy.         (Figure 19)

Everything uses underlying demand (ND + embedded wind + embedded solar).
Normal weekdays = Mon-Fri, not an England bank holiday (holidays package, as in the
notebook) and not 24 Dec - 2 Jan.

Input : NESO_CSV_data/demanddata_<year>.csv
Output: figures/check1_overnight_minimum_2016.png
        figures/check3_summer_shutdown.png and .pdf
        processed/baseline_checks_summary.txt
"""

from pathlib import Path

import holidays
import matplotlib.pyplot as plt
import pandas as pd

# ------------------------------------------------------------------ settings
HERE = Path(__file__).resolve().parent          # paths are relative to this script's folder
DATA_DIR = HERE / "NESO_CSV_data"
OUT_DIR = HERE / "processed"                     # summary text
FIG_DIR = HERE / "figures"                       # plots
OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

FOCUS_YEAR = 2016                         # year for the overnight-minimum check
CONTEXT_YEARS = list(range(2009, 2020))   # pre-COVID years for the summer check
NIGHT_PERIODS = range(1, 13)              # settlement periods 1-12 = 00:00-06:00 local time
CHRISTMAS_DAYS = [(12, d) for d in range(24, 32)] + [(1, 1), (1, 2)]   # 24 Dec - 2 Jan

# England bank holidays for every year used (same source as the notebook)
BANK_HOLIDAYS = pd.to_datetime(list(holidays.UK(subdiv="ENG", years=CONTEXT_YEARS).keys()))

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
FOCUS_COLOR, CONTEXT_COLOR, SECOND_COLOR = "#2a78d6", "#b4b2a9", "#eb6834"

report = []   # lines collected for the summary text file


def say(text=""):
    print(text)
    report.append(str(text))


def tidy(ax):
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


# ------------------------------------------------------------ load raw data
if not DATA_DIR.exists():
    raise FileNotFoundError(f"{DATA_DIR} not found - put the NESO yearly CSVs there")

cols = ["SETTLEMENT_DATE", "SETTLEMENT_PERIOD", "ND",
        "EMBEDDED_WIND_GENERATION", "EMBEDDED_SOLAR_GENERATION"]
frames = []
for y in CONTEXT_YEARS:
    f = DATA_DIR / f"demanddata_{y}.csv"
    frames.append(pd.read_csv(f, usecols=cols))
hh = pd.concat(frames, ignore_index=True)
hh["date"] = pd.to_datetime(hh["SETTLEMENT_DATE"], format="mixed")
hh["GW"] = (hh["ND"] + hh["EMBEDDED_WIND_GENERATION"] + hh["EMBEDDED_SOLAR_GENERATION"]) / 1000

# one row per day: daily mean, and the overnight minimum (00:00-06:00)
daily = hh.groupby("date")["GW"].mean().to_frame("mean_GW")
daily["night_min_GW"] = (hh[hh["SETTLEMENT_PERIOD"].isin(NIGHT_PERIODS)]
                         .groupby("date")["GW"].min())
daily["dow"] = daily.index.dayofweek
daily["is_holiday"] = daily.index.isin(BANK_HOLIDAYS)
daily["is_christmas"] = [(d.month, d.day) in CHRISTMAS_DAYS for d in daily.index]
daily["normal_weekday"] = (daily["dow"] < 5) & ~daily["is_holiday"] & ~daily["is_christmas"]

focus = daily[daily.index.year == FOCUS_YEAR].copy()
say(f"Loaded {len(daily)} days ({daily.index.min().date()} to {daily.index.max().date()})")

# =========================================================================
# CHECK 1: overnight minimum through the focus year (Figure 21)
# =========================================================================
say(f"\n=== CHECK 1: overnight minimum (00:00-06:00), {FOCUS_YEAR} ===")

# monthly medians of the daily values, and the minimum as a % of the mean
monthly_night = focus.groupby(focus.index.month)["night_min_GW"].median()
monthly_mean = focus.groupby(focus.index.month)["mean_GW"].median()
night_share = monthly_night / monthly_mean * 100

table1 = pd.DataFrame({"night_min_GW": monthly_night.round(2),
                       "daily_mean_GW": monthly_mean.round(2),
                       "night_as_%_of_mean": night_share.round(1)})
table1.index = MONTHS
say(table1.to_string())
say(f"-> The overnight minimum is {night_share.min():.0f}-{night_share.max():.0f}% of the daily mean "
    "in every month: it rises and falls with demand, so effects are proportional (log model).")

fig, ax = plt.subplots(figsize=(11, 5.5))
ax.plot(focus.index, focus["mean_GW"], color=CONTEXT_COLOR, linewidth=1, label="Daily mean")
ax.plot(focus.index, focus["night_min_GW"], color=FOCUS_COLOR, linewidth=1.2,
        label="Overnight minimum (00:00-06:00)")
mid_month = pd.to_datetime([f"{FOCUS_YEAR}-{m:02d}-15" for m in range(1, 13)])
ax.plot(mid_month, monthly_night.values, "o", color=FOCUS_COLOR, markersize=7,
        markeredgecolor="white", markeredgewidth=1.5, label="Monthly median of overnight minimum")
ax.set_ylabel("Underlying demand (GW)")
ax.set_title(f"Overnight minimum vs daily mean demand, {FOCUS_YEAR}")
ax.legend(frameon=False, loc="upper center", ncol=3)
tidy(ax)
plt.tight_layout()
plt.savefig(FIG_DIR / "check1_overnight_minimum_2016.png", dpi=150)

# =========================================================================
# CHECK 2: summer weekday dip (Figure 19)
# =========================================================================
say("\n=== CHECK 2: summer weekday dip ===")
# normal weekdays only; each ISO week's mean divided by that year's June weekday mean
summer_rows = []
for y in CONTEXT_YEARS:
    wd = daily[(daily.index.year == y) & daily["normal_weekday"]]
    june = wd[wd.index.month == 6]["mean_GW"].mean()
    s = wd.loc[f"{y}-06-01":f"{y}-09-30"]
    weekly = s.groupby(s.index.isocalendar().week)["mean_GW"].mean() / june
    for wk, r in weekly.items():
        summer_rows.append({"year": y, "week": int(wk), "ratio": r})
summer = pd.DataFrame(summer_rows)
summer_median = summer.groupby("week")["ratio"].median()     # median over 2009-2019
say("Weekday demand relative to June (median over years), by ISO week number:")
say(summer_median.round(3).to_string())
dip_week = summer_median.idxmin()
say(f"-> Lowest week is week {dip_week} at {summer_median.min():.3f} "
    f"({(1 - summer_median.min()) * 100:.1f}% below June).")
say("-> The dip is gradual and lasts about the length of the school holidays, rather than a sharp "
    "one-to-two-week industrial shutdown, so it is modelled as one summer-holiday dummy.")

fig, ax = plt.subplots(figsize=(11, 5.5))
first_context = True
for y, g in summer.groupby("year"):
    is_focus = y == FOCUS_YEAR
    if is_focus:
        label = str(y)
    elif first_context:
        label = "Other years"          # label the grey lines once
        first_context = False
    else:
        label = None
    ax.plot(g["week"], g["ratio"], marker="o" if is_focus else None,
            color=FOCUS_COLOR if is_focus else CONTEXT_COLOR,
            linewidth=2.2 if is_focus else 1, zorder=3 if is_focus else 2,
            label=label)
ax.plot(summer_median.index, summer_median.values, color=SECOND_COLOR, linestyle="--",
        linewidth=2, label="Median of all years")
ax.axhline(1, color="grey", linestyle=":", linewidth=1)
ax.set_xticks(range(22, 41, 2))       # whole week numbers
ax.set_xlabel("ISO week number (week 22-23 = early June, 31 = early August, 39 = late September)")
ax.set_ylabel("Weekday demand / June weekday average")
ax.set_title(f"Summer weekday demand, {CONTEXT_YEARS[0]}-{CONTEXT_YEARS[-1]} "
             "(normal weekdays only)")
ax.legend(frameon=False)
tidy(ax)
plt.tight_layout()
plt.savefig(FIG_DIR / "check3_summer_shutdown.png", dpi=150)
plt.savefig(FIG_DIR / "check3_summer_shutdown.pdf", bbox_inches="tight")

# ------------------------------------------------------------------ save
(OUT_DIR / "baseline_checks_summary.txt").write_text("\n".join(report))
print(f"\nSaved plots to {FIG_DIR} and baseline_checks_summary.txt to {OUT_DIR}")

plt.show()
