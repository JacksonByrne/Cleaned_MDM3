"""
shape_2025_check.py
===================

MDM3 - does the 2009-2019 shape model still describe recent years?

The shape model (demand_shape_pca.py) was fitted on 2009-2019. Since then
COVID (2020-21, more home working), the energy price crisis (2022-23) and
electrification (EVs, heat pumps) may have changed WHEN in the day people use
electricity. This script tests that on 2020-2025 data the model never saw.

For every year 2009-2025 it compares three daily shapes:
    actual       the real shape: log(demand) - log(daily mean)
    rebuilt      the real shape rebuilt from the 2009-2019 PCA components
                 (tests whether the OLD components can still describe NEW days:
                 if not, a genuinely new shape pattern has appeared)
    predicted    the shape the 2009-2019 calendar regression predicts for that
                 date (tests whether the calendar EFFECTS have changed)

The prediction needs the long-term trend for years outside 2009-2019, so it is
done two ways:
    "trend extrapolated"   trend carried on to 2025
    "trend frozen"         trend held at its end-2019 value

2009-2019 is in-sample and gives the reference error; 2020-2025 is the test.
The shape errors are in log units x 100 = roughly % of the daily mean.

Finally, for TARGET_YEARS (default 2025), the prediction errors of the PC scores
are regressed on the calendar dummies: this shows WHICH effects have changed
(e.g. Mondays and Fridays after home working).

Used in the report: "Structural change after 2019" (Appendix A.4) and the post-2019
point in the Discussion - shape error about 2% to 2019, 3% in 2020, 5.2% in 2025;
2025 nights higher and morning peak lower than predicted.

Inputs
    NESO_CSV_data/demanddata_2009.csv ... demanddata_2025.csv
    processed/pca_components.csv, processed/calendar_coefficients.csv
        (from demand_shape_pca.py - not re-fitted here)
Outputs (processed/shape_check/)
    shape_error_by_year.csv, shape_check_summary.txt,
    changed_effects_<years>.csv, and four figures

Run:   python shape_2025_check.py
Needs: pandas numpy statsmodels matplotlib holidays
"""

from pathlib import Path

import holidays
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

# =============================================================================
# SETTINGS
# =============================================================================
HERE = Path(__file__).resolve().parent          # paths are relative to this script's folder
DATA_DIR_OPTIONS = [HERE / "NESO_CSV_data"]
PCA_DIR_OPTIONS = [HERE / "processed"]           # where demand_shape_pca.py saves its outputs
OUT_DIR = HERE / "processed" / "shape_check"
YEARS = range(2009, 2026)          # 2009-2019 = fitted years, 2020-2025 = test
FIT_END = 2019                     # last year the PCA model was fitted on
TARGET_YEARS = [2025]              # years for the "which effects changed" regression
HAC_LAGS = 7
# must match demand_shape_pca.py
SUMMER_START, SUMMER_END = (7, 21), (8, 31)

report = []


def say(text=""):
    print(text)
    report.append(str(text))


def first_existing(options, must_contain):
    for d in options:
        if (d / must_contain).exists():
            return d
    raise FileNotFoundError(f"{must_contain} not found in any of {[str(o) for o in options]}")


# =============================================================================
# 1. Load NESO data 2009-2025 -> day x 48 matrix of underlying demand
#    (same steps as demand_shape_pca.py)
# =============================================================================
data_dir = first_existing(DATA_DIR_OPTIONS, "demanddata_2019.csv")
frames = []
for year in YEARS:
    f = data_dir / f"demanddata_{year}.csv"
    if not f.exists():
        say(f"  {f.name} not found - skipped")
        continue
    df = pd.read_csv(f)
    df.columns = df.columns.str.upper()          # recent files can differ in case
    df["date"] = pd.to_datetime(df["SETTLEMENT_DATE"], format="mixed").dt.normalize()
    df = df[df["date"].dt.year == year]
    df["gw"] = (df["ND"] + df["EMBEDDED_WIND_GENERATION"] + df["EMBEDDED_SOLAR_GENERATION"]) / 1000
    frames.append(df[["date", "SETTLEMENT_PERIOD", "gw"]])
long = pd.concat(frames, ignore_index=True)

n_per_day = long.groupby("date")["SETTLEMENT_PERIOD"].transform("count")
long = long[n_per_day == 48]                      # drop clock-change days, as the PCA does
Y = long.pivot_table(index="date", columns="SETTLEMENT_PERIOD", values="gw", aggfunc="first")
Y = Y[~(Y.isna().any(axis=1) | (Y <= 0).any(axis=1))]

level = np.log(Y.mean(axis=1))
shape = np.log(Y).sub(level, axis=0)              # s_{d,h} = log y - log(daily mean)
say(f"Days loaded: {len(Y)} ({Y.index.min().date()} to {Y.index.max().date()})")

# =============================================================================
# 2. Calendar flags - identical definitions to demand_shape_pca.py
# =============================================================================
dates = Y.index
cal = pd.DataFrame(index=dates)
dow = dates.dayofweek
md = list(zip(dates.month, dates.day))
core = {(12, 25), (12, 26), (1, 1)}
runup = {(12, d) for d in range(19, 24)}
between = {(12, 24)} | {(12, d) for d in range(27, 32)} | {(1, 2)}
cal["xmas_core"] = [int(x in core) for x in md]
cal["xmas_runup"] = [int(x in runup) for x in md]
cal["xmas_between"] = [int(x in between) for x in md]
in_xmas = cal[["xmas_core", "xmas_runup", "xmas_between"]].sum(axis=1) > 0
uk = holidays.UK(subdiv="ENG", years=sorted(set(dates.year)))
cal["bank_hol"] = (np.array([d in uk for d in dates.date]) & ~in_xmas.values).astype(int)
cal["summer_hol"] = [int(SUMMER_START <= x <= SUMMER_END) for x in md]
cal["mon"], cal["fri"] = (dow == 0).astype(int), (dow == 4).astype(int)
cal["sat"], cal["sun"] = (dow == 5).astype(int), (dow == 6).astype(int)
noon = (dates + pd.Timedelta(hours=12)).tz_localize("Europe/London")
cal["bst"] = [int(t.utcoffset() == pd.Timedelta(hours=1)) for t in noon]
cal["year_frac"] = (dates.dayofyear - 1) / np.where(dates.is_leap_year, 366, 365)
cal["trend"] = (dates - pd.Timestamp("2009-01-01")).days / 365.25
cal["normal_day"] = ((cal["bank_hol"] == 0) & ~in_xmas).astype(int)
cal["daytype"] = np.select([cal["normal_day"] == 0, dow == 5, dow == 6],
                           ["holiday", "Saturday", "Sunday"], "weekday")

# =============================================================================
# 3. The 2009-2019 shape model (not re-fitted)
# =============================================================================
pca_dir = first_existing(PCA_DIR_OPTIONS, "pca_components.csv")
comps = pd.read_csv(pca_dir / "pca_components.csv")
coefs = pd.read_csv(pca_dir / "calendar_coefficients.csv")
pcs = [c for c in comps.columns if c.startswith("PC")]
mean_shape = comps["mean_shape"].values            # 48
phi = comps[pcs].values.T                          # n x 48
times = comps["local_time"].tolist()
trend_end = (pd.Timestamp(f"{FIT_END + 1}-01-01") - pd.Timestamp("2009-01-01")).days / 365.25


def predict(name, cal_rows, freeze_trend):
    """Calendar-regression prediction for one response, using its saved coefficients."""
    c = coefs[coefs["response"] == name].set_index("term")["coef"]
    out = pd.Series(c.get("const", 0.0), index=cal_rows.index)
    for term, b in c.items():
        if term == "const":
            continue
        if term.startswith(("cos", "sin")):
            j = int(term[3:])
            f = np.cos if term.startswith("cos") else np.sin
            out += b * f(2 * np.pi * j * cal_rows["year_frac"])
        elif term == "trend":
            t = cal_rows["trend"].clip(upper=trend_end) if freeze_trend else cal_rows["trend"]
            out += b * t
        else:
            out += b * cal_rows[term]
    return out


# actual scores = projection of every day's shape onto the OLD components
z_act = pd.DataFrame((shape.values - mean_shape) @ phi.T, index=dates, columns=pcs)
rebuilt = mean_shape + z_act.values @ phi           # best the old components can do

pred = {}
for mode, freeze in [("trend extrapolated", False), ("trend frozen", True)]:
    z_pred = pd.DataFrame({pc: predict(pc, cal, freeze) for pc in pcs})
    pred[mode] = {"z": z_pred, "shape": mean_shape + z_pred.values @ phi,
                  "level": predict("level", cal, freeze)}

# =============================================================================
# 4. Errors by year
# =============================================================================
def rms(a):
    return float(np.sqrt(np.mean(a ** 2)) * 100)     # log units x 100 ~ % of daily mean


S = shape.values
rows = []
for y in sorted(set(dates.year)):
    m = (dates.year == y)
    centred = S[m] - mean_shape
    row = {"year": y, "fitted_years": y <= FIT_END, "days": int(m.sum()),
           # share of the year's shape variation the old components capture
           "old_components_explain_%": 100 * (1 - ((S[m] - rebuilt[m]) ** 2).sum()
                                              / (centred ** 2).sum()),
           "rebuild_error_%": rms(S[m] - rebuilt[m])}
    for mode in pred:
        row[f"shape_error_% ({mode})"] = rms(S[m] - pred[mode]["shape"][m])
        row[f"level_bias_% ({mode})"] = 100 * float(np.mean(level[m] - pred[mode]["level"][m]))
    rows.append(row)
by_year = pd.DataFrame(rows).set_index("year")

ref = by_year[by_year["fitted_years"]]
say("\n=== Shape errors by year (log x 100 ~ % of the daily mean, per half-hour) ===")
say("rebuild = how well the OLD 2009-2019 components describe the year's real shapes")
say("shape error = calendar-model prediction vs real shape")
say(by_year.drop(columns="fitted_years").round(2).to_string())
say(f"\nReference (fitted years 2009-{FIT_END}): rebuild error {ref['rebuild_error_%'].mean():.2f}%, "
    f"shape error {ref['shape_error_% (trend extrapolated)'].mean():.2f}%")
say("level bias = actual minus predicted daily level (%). Outside 2009-2019 it also contains "
    "COVID, the price crisis and weather, so it is shown only for information.")

# by day type for the target years
tgt = dates.year.isin(TARGET_YEARS)
say(f"\n=== {TARGET_YEARS}: shape error by day type (trend extrapolated) vs fitted years ===")
dt_rows = []
for dtype in ["weekday", "Saturday", "Sunday", "holiday"]:
    for label, m in [(f"{TARGET_YEARS}", tgt), (f"2009-{FIT_END}", dates.year <= FIT_END)]:
        mm = m & (cal["daytype"] == dtype).values
        if mm.sum():
            dt_rows.append({"day type": dtype, "period": label, "days": int(mm.sum()),
                            "shape_error_%": rms(S[mm] - pred["trend extrapolated"]["shape"][mm]),
                            "rebuild_error_%": rms(S[mm] - rebuilt[mm])})
say(pd.DataFrame(dt_rows).round(2).to_string(index=False))

# =============================================================================
# 5. Which calendar effects have changed in the target years?
# =============================================================================
say(f"\n=== Which effects changed in {TARGET_YEARS}? ===")
say("Prediction error of each PC score (actual - predicted, trend extrapolated) regressed on the "
    "calendar dummies. The constant = an average shape change on a normal Tue-Thu; each dummy = "
    "how much that day type's effect has changed on top. Size is shown as the largest change in "
    "demand over the day, as % of the daily mean.")
terms = ["mon", "fri", "sat", "sun", "bank_hol", "xmas_runup", "xmas_core",
         "xmas_between", "bst", "summer_hol"]
err_z = z_act - pred["trend extrapolated"]["z"]
change_rows = []
for pc in pcs:
    X = sm.add_constant(cal.loc[tgt, terms])
    X = X.loc[:, X.std() > 0].copy()
    X["const"] = 1.0
    r = sm.OLS(err_z.loc[tgt, pc], X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})
    load = np.abs(comps[pc].values)
    for t in r.params.index:
        change_rows.append({"component": pc, "term": t, "change": r.params[t], "p": r.pvalues[t],
                            "max_%_of_demand": 100 * abs(r.params[t]) * load.max(),
                            "at_time": times[int(load.argmax())]})
changes = pd.DataFrame(change_rows)
sig = changes[(changes["p"] < 0.01) & (changes["max_%_of_demand"] > 0.5)].sort_values(
    "max_%_of_demand", ascending=False)
say("Significant (p < 0.01) and larger than 0.5% of demand:")
say(sig.round(4).to_string(index=False) if len(sig) else "  none")

# where in the day the target-year weekday shape differs from the prediction
# (Appendix A.4: nights higher, morning peak lower than expected)
wk = tgt & (cal["daytype"] == "weekday").values
diff_by_time = pd.Series(100 * (S[wk] - pred["trend extrapolated"]["shape"][wk]).mean(axis=0), index=times)
say(f"\n=== {TARGET_YEARS} weekdays: actual - predicted shape by time of day (% of daily mean) ===")
say(diff_by_time.iloc[::2].round(1).to_string())      # every hour

# =============================================================================
# 6. Figures
# =============================================================================
OUT_DIR.mkdir(parents=True, exist_ok=True)
tick = list(range(0, 48, 6))

# (a) errors by year
fig, ax = plt.subplots(figsize=(10, 4))
yrs = by_year.index
col = ["#b4b2a9" if f else "#2a78d6" for f in by_year["fitted_years"]]
ax.bar(yrs - 0.2, by_year["shape_error_% (trend extrapolated)"], 0.4, color=col,
       label="calendar prediction (trend extrapolated)")
ax.plot(yrs, by_year["rebuild_error_%"], "ko-", ms=4, label="rebuild with old components")
ax.axvline(FIT_END + 0.5, color="grey", ls="--", lw=1)
ax.text(FIT_END + 0.6, ax.get_ylim()[1] * 0.92, "not seen by the model", fontsize=9, color="grey")
ax.set(ylabel="Shape error (% of daily mean)", title="How well the 2009-2019 shape model fits each year")
ax.set_xticks(list(yrs)); ax.tick_params(axis="x", rotation=90); ax.legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT_DIR / "shape_error_by_year.png", dpi=150); plt.close(fig)

# (b) average target-year profile vs prediction, by day type
fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
ref_years = (dates.year >= FIT_END - 2) & (dates.year <= FIT_END)
for ax, dtype in zip(axes, ["weekday", "Saturday", "Sunday"]):
    m = tgt & (cal["daytype"] == dtype).values
    r = ref_years & (cal["daytype"] == dtype).values
    ax.plot(np.exp(S[m].mean(axis=0)), "k", lw=2, label=f"actual {TARGET_YEARS}")
    ax.plot(np.exp(pred["trend extrapolated"]["shape"][m].mean(axis=0)), "#2a78d6", ls="--",
            label="predicted (trend extrapolated)")
    ax.plot(np.exp(pred["trend frozen"]["shape"][m].mean(axis=0)), "#eb6834", ls=":",
            label="predicted (trend frozen)")
    ax.plot(np.exp(S[r].mean(axis=0)), "#b4b2a9", label=f"actual {FIT_END - 2}-{FIT_END}")
    ax.set_title(dtype); ax.set_xticks(tick); ax.set_xticklabels([times[i] for i in tick])
    ax.set_xlabel("Local time")
axes[0].set_ylabel("Demand / daily mean"); axes[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT_DIR / "profile_target_vs_predicted.png", dpi=150); plt.close(fig)

# (c) where in the day the prediction is wrong, target years, by day type
fig, ax = plt.subplots(figsize=(10, 4))
for dtype, c in [("weekday", "#2a78d6"), ("Saturday", "#eb6834"), ("Sunday", "#1baf7a")]:
    m = tgt & (cal["daytype"] == dtype).values
    ax.plot(100 * (S[m] - pred["trend extrapolated"]["shape"][m]).mean(axis=0), color=c,
            marker=".", label=dtype)
ax.axhline(0, color="k", lw=0.8)
ax.set_xticks(tick); ax.set_xticklabels([times[i] for i in tick])
ax.set(xlabel="Local time", ylabel="Actual - predicted (% of daily mean)",
       title=f"Where the {TARGET_YEARS} shape differs from the 2009-2019 model")
ax.legend(); fig.tight_layout(); fig.savefig(OUT_DIR / "error_by_time_of_day.png", dpi=150)
plt.close(fig)

# (d) prediction error of each PC score by year
by_year_z = err_z.groupby(dates.year).mean()
fig, axes = plt.subplots(1, len(pcs), figsize=(3.6 * len(pcs), 3.2), sharey=True)
for ax, pc in zip(np.atleast_1d(axes), pcs):
    ax.bar(by_year_z.index, by_year_z[pc],
           color=["#b4b2a9" if y <= FIT_END else "#2a78d6" for y in by_year_z.index])
    ax.axhline(0, color="k", lw=0.8); ax.set_title(f"{pc}: actual - predicted")
    ax.tick_params(axis="x", rotation=90)
np.atleast_1d(axes)[0].set_ylabel("Mean score error")
fig.tight_layout(); fig.savefig(OUT_DIR / "score_error_by_year.png", dpi=150); plt.close(fig)

by_year.to_csv(OUT_DIR / "shape_error_by_year.csv")
changes.to_csv(OUT_DIR / f"changed_effects_{'_'.join(map(str, TARGET_YEARS))}.csv", index=False)
(OUT_DIR / "shape_check_summary.txt").write_text("\n".join(report))
print(f"\nSaved results and figures in {OUT_DIR}/")
