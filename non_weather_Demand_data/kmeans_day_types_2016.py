"""
K-means cluster analysis of daily demand profiles (2016, checked on 2014-2019).

Question: if we group days purely by the shape and relative level of their
24-hour demand profile, WITHOUT telling the algorithm the day of the week or
the date, which groups appear? If the groups line up with weekdays, Saturdays,
Sundays, bank holidays, Christmas and the seasons, that is data-driven
evidence for which base-load (non-weather) day types the model needs.

Method
  1. Hourly underlying demand (UTC file) is converted to UK local time,
     because people's routines follow the local clock.
  2. Each day becomes a vector of 24 hourly values.
  3. Each value is divided by the centred 7-day average of daily demand
     (the same normalisation as the weekly-cycle analysis). This removes the
     seasonal LEVEL, but keeps:
       - the daily SHAPE (e.g. winter evening peak vs flat summer evening)
       - the RELATIVE LEVEL of the day (weekends sit ~10% below their week)
  4. K-means is run for k = 2..10; the number of clusters is chosen with the
     elbow (inertia) and silhouette score.
  5. The clusters are compared with the calendar (day type, month), and the
     2016 clusters are tested on other years (2014-2019).

Clock-change days (23 h and 25 h) are left out of the clustering because
they do not have exactly 24 local hours.

Used in the report: Figure 18 (kmeans_calendar_2016.png) and "the same split held
in 2014-2019" (kmeans_other_years.csv), Appendix A.2.

Input : processed/demand_2009_2019_1h_utc.csv  (from demand_2009_2019_1h_utc.py)
Output: processed/kmeans/  (CSVs and a summary text file), figures/ (plots)
"""

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

# ------------------------------------------------------------------ settings
HERE = Path(__file__).resolve().parent
IN_FILE = HERE / "processed" / "demand_2009_2019_1h_utc.csv"
OUT_DIR = HERE / "processed" / "kmeans"    # tables and summary text
FIG_DIR = HERE / "figures"                 # plots

DEMAND_COL = "underlying_MW"          # "ND_MW" to repeat on national demand
FOCUS_YEAR = 2016                     # year the clusters are built on
CHECK_YEARS = [2014, 2015, 2017, 2018, 2019]   # years used to test them
K_RANGE = range(2, 11)
CHOSEN_K = None    # None = use the k with the best silhouette score.
                   # After looking at k_selection.png you can set e.g. CHOSEN_K = 4
RANDOM_STATE = 0   # fixed so the results are reproducible
N_INIT = 50        # K-means is restarted 50 times from random centres; best kept

# England & Wales bank holidays 2014-2019 (incl. substitute days). Written out by hand;
# these are the same dates the holidays package gives (used in the notebook).
BANK_HOLIDAYS = pd.to_datetime([
    "2014-01-01", "2014-04-18", "2014-04-21", "2014-05-05", "2014-05-26", "2014-08-25", "2014-12-25", "2014-12-26",
    "2015-01-01", "2015-04-03", "2015-04-06", "2015-05-04", "2015-05-25", "2015-08-31", "2015-12-25", "2015-12-28",
    "2016-01-01", "2016-03-25", "2016-03-28", "2016-05-02", "2016-05-30", "2016-08-29", "2016-12-26", "2016-12-27",
    "2017-01-02", "2017-04-14", "2017-04-17", "2017-05-01", "2017-05-29", "2017-08-28", "2017-12-25", "2017-12-26",
    "2018-01-01", "2018-03-30", "2018-04-02", "2018-05-07", "2018-05-28", "2018-08-27", "2018-12-25", "2018-12-26",
    "2019-01-01", "2019-04-19", "2019-04-22", "2019-05-06", "2019-05-27", "2019-08-26", "2019-12-25", "2019-12-26",
])

DAY_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
DAY_TYPES = DAY_NAMES + ["Bank hol", "Christmas"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

# Categorical colours, always in this order (colour-blind-checked palette),
# plus a line style per cluster so lines can be told apart without colour
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
          "#e87ba4", "#008300", "#6250d6", "#e34948"]
LINESTYLES = ["-", "--", ":", "-.", (0, (5, 1)), (0, (3, 1, 1, 1)), (0, (1, 1)), (0, (8, 2))]

report = []


def say(text=""):
    print(text)
    report.append(str(text))


def tidy(ax):
    ax.grid(axis="y", color="#e1e0d9", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def day_type(date):
    """Calendar label for a day: Christmas and bank holidays override weekday."""
    if (date.month == 12 and date.day >= 24) or (date.month == 1 and date.day <= 2):
        return "Christmas"           # 24 Dec - 2 Jan
    if date in BANK_HOLIDAYS:
        return "Bank hol"
    return DAY_NAMES[date.dayofweek]


# ---------------------------------------------------------------- load data
src = IN_FILE
if not src.exists():
    raise FileNotFoundError(f"{src} not found - run demand_2009_2019_1h_utc.py first")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(exist_ok=True)

df = pd.read_csv(src, usecols=["hour_utc", DEMAND_COL])
local = pd.to_datetime(df["hour_utc"], utc=True).dt.tz_convert("Europe/London")
df["date"] = local.dt.tz_localize(None).dt.normalize()
df["hour"] = local.dt.hour
df["GW"] = df[DEMAND_COL] / 1000

# Daily mean demand (all days, incl. clock-change days) and its centred
# 7-day average: every window holds one of each weekday, so the weekly
# cycle cancels and only the seasonal level is left
daily_mean = df.groupby("date")["GW"].mean().asfreq("D")
ma7 = daily_mean.rolling(7, center=True).mean()

# 24-value profile per day; keep only days with exactly 24 local hours
hours_per_day = df.groupby("date")["hour"].agg(["size", "nunique"])
full_days = hours_per_day[(hours_per_day["size"] == 24) & (hours_per_day["nunique"] == 24)].index
profiles = (df[df["date"].isin(full_days)]
            .pivot_table(index="date", columns="hour", values="GW", aggfunc="mean"))

# Normalise: each hour divided by the 7-day average of daily demand
X_all = profiles.div(ma7.reindex(profiles.index), axis=0).dropna()

info = pd.DataFrame(index=X_all.index)
info["day_type"] = [day_type(d) for d in info.index]
info["month"] = info.index.month
info["daily_mean_GW"] = daily_mean.reindex(info.index)
info["relative_level"] = X_all.mean(axis=1)   # = day mean / 7-day mean

say(f"Input: {src}")
say(f"Days available for clustering: {len(X_all)} "
    f"({X_all.index.min().date()} to {X_all.index.max().date()}); "
    f"clock-change days and the first/last 3 days are excluded.")


def year_data(year):
    mask = X_all.index.year == year
    return X_all[mask], info[mask]


X, lab = year_data(FOCUS_YEAR)
say(f"{FOCUS_YEAR}: {len(X)} days x 24 hourly features")

# ======================================================== 1. choose k
say("\n=== 1. Choosing the number of clusters k (fitted on "
    f"{FOCUS_YEAR}) ===")
rows = []
for k in K_RANGE:
    km_k = KMeans(n_clusters=k, n_init=N_INIT, random_state=RANDOM_STATE).fit(X)
    rows.append({"k": k,
                 "inertia": km_k.inertia_,
                 "silhouette": silhouette_score(X, km_k.labels_)})
k_table = pd.DataFrame(rows).set_index("k")
say(k_table.round(4).to_string())
say("inertia   = total squared distance of days to their cluster centre "
    "(always falls as k rises; look for the 'elbow' where it stops falling fast)")
say("silhouette = how much closer each day is to its own cluster than to the "
    "next nearest (-1 to 1; higher = better separated)")
k_table.to_csv(OUT_DIR / "k_selection.csv")

best_sil_k = int(k_table["silhouette"].idxmax())
K = CHOSEN_K if CHOSEN_K is not None else best_sil_k
say(f"Best silhouette: k = {best_sil_k}.  Using k = {K}"
    + ("" if CHOSEN_K is None else " (set by CHOSEN_K)") + ".")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(k_table.index, k_table["inertia"], marker="o", color=COLORS[0], linewidth=2)
axes[0].set_title("Elbow: within-cluster inertia")
axes[0].set_ylabel("Inertia (sum of squared distances)")
axes[1].plot(k_table.index, k_table["silhouette"], marker="o", color=COLORS[0], linewidth=2)
axes[1].set_title("Silhouette score")
axes[1].set_ylabel("Mean silhouette")
for ax in axes:
    ax.axvline(K, color="#b4b2a9", linestyle="--", linewidth=1)
    ax.set_xlabel("Number of clusters k")
    ax.set_xticks(list(K_RANGE))
    tidy(ax)
fig.suptitle(f"Choosing k for daily demand profiles, {FOCUS_YEAR}")
fig.tight_layout()
fig.savefig(FIG_DIR / "k_selection.png", dpi=200)

# ======================================================== 2. final fit
km = KMeans(n_clusters=K, n_init=N_INIT, random_state=RANDOM_STATE).fit(X)

# Re-number clusters 1..K from highest to lowest relative level, so the
# numbering is stable and readable (cluster 1 = busiest days)
centres = pd.DataFrame(km.cluster_centers_, columns=range(24))
order = centres.mean(axis=1).sort_values(ascending=False).index.tolist()
relabel = {old: new + 1 for new, old in enumerate(order)}
lab = lab.copy()
lab["cluster"] = [relabel[c] for c in km.labels_]
centres.index = [relabel[c] for c in centres.index]
centres = centres.sort_index()


def predict(Xy):
    return np.array([relabel[c] for c in km.predict(Xy)])


# ======================================================== 3. describe clusters
say(f"\n=== 2. The {K} clusters ({FOCUS_YEAR}) ===")
dist = np.linalg.norm(X.values - centres.loc[lab["cluster"]].values, axis=1)
summary = pd.DataFrame({
    "n_days": lab["cluster"].value_counts().sort_index(),
    "relative_level": centres.mean(axis=1).round(3),
    "mean_daily_GW": lab.groupby("cluster")["daily_mean_GW"].mean().round(2),
    "peak_hour": centres.idxmax(axis=1),
    "min_hour": centres.idxmin(axis=1),
    "peak_to_min": (centres.max(axis=1) / centres.min(axis=1)).round(2),
    "evening_minus_midday": (centres[[17, 18, 19]].mean(axis=1)
                             - centres[[11, 12, 13]].mean(axis=1)).round(3),
    "spread_within": pd.Series(dist, index=lab.index).groupby(lab["cluster"].values).mean().round(3),
})
summary.index.name = "cluster"
say(summary.to_string())
say("relative_level       = average of the centre profile = day mean / 7-day mean "
    "(1.04 ~ busy weekday, 0.90 ~ Sunday)")
say("evening_minus_midday = (17-20h) minus (11-14h); positive = evening peak above midday")
say("spread_within        = average distance of days from their centre (smaller = tighter)")

# Calendar make-up of each cluster
by_type = pd.crosstab(lab["cluster"], lab["day_type"]).reindex(columns=DAY_TYPES, fill_value=0)
by_month = pd.crosstab(lab["cluster"], lab["month"]).reindex(columns=range(1, 13), fill_value=0)
by_month.columns = MONTHS
say("\nDays in each cluster by day type:")
say(by_type.to_string())
say("\nDays in each cluster by month:")
say(by_month.to_string())

# For each day type: which cluster holds most of those days, and how cleanly
say("\nWhere each day type goes (majority cluster and share of days):")
type_rows = []
for t in DAY_TYPES:
    counts = by_type[t]
    if counts.sum() == 0:
        continue
    main = int(counts.idxmax())
    type_rows.append({"day_type": t, "n_days": int(counts.sum()),
                      "main_cluster": main,
                      "share_in_main_%": round(100 * counts.max() / counts.sum(), 1)})
type_table = pd.DataFrame(type_rows).set_index("day_type")
say(type_table.to_string())

say("\nBank holidays and Christmas days, with their cluster:")
special = lab[lab["day_type"].isin(["Bank hol", "Christmas"])]
for d, r in special.iterrows():
    say(f"  {d.date()} {DAY_NAMES[d.dayofweek]}  {r['day_type']:<9}  "
        f"cluster {r['cluster']}  (level {r['relative_level']:.3f})")

# Cluster levels relative to the main working-day cluster
weekday_cluster = int(by_type[["Tue", "Wed", "Thu"]].sum(axis=1).idxmax())
params = summary[["n_days", "relative_level"]].copy()
params["level_vs_weekday_cluster_%"] = (
    100 * (summary["relative_level"] / summary.loc[weekday_cluster, "relative_level"] - 1)).round(1)
params["main_day_types"] = [
    ", ".join(f"{t} {n}" for t, n in by_type.loc[c].sort_values(ascending=False).items() if n > 0)
    for c in params.index]
params["main_months"] = [
    ", ".join(m for m, n in by_month.loc[c].sort_values(ascending=False).items() if n > 0)
    for c in params.index]
say(f"\nCluster parameters (cluster {weekday_cluster} = main Tue-Thu cluster):")
say(params.drop(columns=["main_months"]).to_string())

# ======================================================== 4. other years
say(f"\n=== 3. Do the {FOCUS_YEAR} clusters hold in other years? ===")
say("Each year's days are (a) assigned to the nearest 2016 centre and "
    "(b) clustered from scratch with the same k.")
say("Adjusted Rand index (ARI) compares (a) with (b): 1 = identical grouping, 0 = no better than chance.")
check_rows = []
for y in CHECK_YEARS:
    Xy, ly = year_data(y)
    if len(Xy) == 0:
        say(f"  {y}: no data, skipped")
        continue
    pred = predict(Xy)
    own = KMeans(n_clusters=K, n_init=N_INIT, random_state=RANDOM_STATE).fit_predict(Xy)
    # share of each day type that lands in the same cluster as in 2016
    same = [(ly["day_type"].values == t) & (pred == type_table.loc[t, "main_cluster"])
            for t in type_table.index]
    in_type = [(ly["day_type"].values == t) for t in type_table.index]
    agree = 100 * sum(s.sum() for s in same) / max(1, sum(i.sum() for i in in_type))
    check_rows.append({
        "year": y, "n_days": len(Xy),
        "ARI_vs_own_clustering": round(adjusted_rand_score(own, pred), 3),
        "day_types_in_2016_cluster_%": round(agree, 1),
        "mean_dist_to_2016_centre": round(float(np.linalg.norm(
            Xy.values - centres.loc[pred].values, axis=1).mean()), 3),
    })
check_table = pd.DataFrame(check_rows).set_index("year")
say(check_table.to_string())
say(f"For reference, 2016's own mean distance to its centres is {dist.mean():.3f}.")
check_table.to_csv(OUT_DIR / "kmeans_other_years.csv")

# ======================================================== 5. save + plot
lab_out = lab.copy()
lab_out["weekday"] = [DAY_NAMES[d.dayofweek] for d in lab_out.index]
lab_out.round(4).to_csv(OUT_DIR / f"kmeans_day_labels_{FOCUS_YEAR}.csv", index_label="date")
centres.round(4).to_csv(OUT_DIR / f"kmeans_centres_{FOCUS_YEAR}.csv", index_label="cluster")
params.to_csv(OUT_DIR / f"kmeans_cluster_parameters_{FOCUS_YEAR}.csv")
by_type.to_csv(OUT_DIR / f"kmeans_by_daytype_{FOCUS_YEAR}.csv")
by_month.to_csv(OUT_DIR / f"kmeans_by_month_{FOCUS_YEAR}.csv")

# (a) cluster centre profiles
fig, ax = plt.subplots(figsize=(9, 5))
for i, c in enumerate(centres.index):
    ax.plot(range(24), centres.loc[c], color=COLORS[i % 8], linestyle=LINESTYLES[i % 8],
            linewidth=2, label=f"Cluster {c} ({summary.loc[c, 'n_days']} days)")
ax.axhline(1, color="#b4b2a9", linewidth=1)
ax.set_xticks(range(0, 24, 2))
ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)], rotation=45)
ax.set_xlabel("Hour of day (UK local time)")
ax.set_ylabel("Demand / centred 7-day average")
ax.set_title(f"K-means cluster centres: typical daily profiles, {FOCUS_YEAR} (k = {K})")
ax.legend(frameon=False, fontsize=9)
tidy(ax)
fig.tight_layout()
fig.savefig(FIG_DIR / f"kmeans_centres_{FOCUS_YEAR}.png", dpi=200)

# (b) calendar: one square per day, coloured by cluster
year_days = pd.date_range(f"{FOCUS_YEAR}-01-01", f"{FOCUS_YEAR}-12-31", freq="D")
first_monday = year_days[0] - pd.Timedelta(days=year_days[0].dayofweek)
n_weeks = (year_days[-1] - first_monday).days // 7 + 1
grid = np.full((7, n_weeks), np.nan)
for d in year_days:
    w = (d - first_monday).days // 7
    if d in lab.index:
        grid[d.dayofweek, w] = lab.loc[d, "cluster"]
# name each cluster by what it is (the one holding most Saturdays = non-working days),
# and colour by lightness so it also reads in black and white
sat_share = {c: (lab.loc[lab["cluster"] == c].index.dayofweek == 5).mean() for c in centres.index}
non_working = max(sat_share, key=sat_share.get)
NAMES = {c: ("Non-working-day shape" if c == non_working else "Working-day shape")
         for c in centres.index}
CAL_COLORS = ["#f4b183" if c == non_working else "#1f3b73" for c in centres.index]
cmap = ListedColormap(CAL_COLORS[:K])
cmap.set_bad("#f0efec")      # excluded days (clock changes, year ends)
fig, ax = plt.subplots(figsize=(13, 3.2))
ax.imshow(np.ma.masked_invalid(grid), aspect="auto", cmap=cmap,
          vmin=0.5, vmax=K + 0.5, interpolation="nearest")
# white grid lines between squares
ax.set_xticks(np.arange(-0.5, n_weeks, 1), minor=True)
ax.set_yticks(np.arange(-0.5, 7, 1), minor=True)
ax.grid(which="minor", color="white", linewidth=1.5)
ax.tick_params(which="minor", length=0)
for d in year_days:
    if d in BANK_HOLIDAYS:
        ax.text((d - first_monday).days // 7, d.dayofweek, "B", ha="center", va="center",
        fontsize=8, color="black", fontweight="bold",
        path_effects=[pe.withStroke(linewidth=2, foreground="white")])
month_starts = [pd.Timestamp(FOCUS_YEAR, m, 1) for m in range(1, 13)]
ax.set_xticks([(m - first_monday).days // 7 for m in month_starts])
ax.set_xticklabels(MONTHS)
ax.set_yticks(range(7))
ax.set_yticklabels(DAY_NAMES)
for side in ax.spines.values():
    side.set_visible(False)
handles = [Patch(color=CAL_COLORS[i], label=NAMES[c]) for i, c in enumerate(centres.index)]
handles.append(Patch(color="#f0efec", label="Not clustered"))
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.12),
          ncol=K + 1, frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(FIG_DIR / f"kmeans_calendar_{FOCUS_YEAR}.png", dpi=200)

(OUT_DIR / f"kmeans_summary_{FOCUS_YEAR}.txt").write_text("\n".join(report))
print(f"\nSaved CSVs and summary to {OUT_DIR}, plots to {FIG_DIR}")
plt.show()
