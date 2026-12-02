"""
cross_check.py
==============

MDM3 - checks the MAIN non-weather model (Izzy's hourly notebook) against the
independent CHECKER (Cate's daily level + shape PCA, demand_shape_pca.py).

Idea
----
The PCA script describes every day of real demand by
    level  M_d       = log(daily mean demand)
    shape  scores z  = how much of each PCA component the day's shape has
and regresses those on the calendar (Fourier seasons, trend, day of week, bank
holidays, 3 Christmas periods, BST, summer holidays).

Here the SAME level/shape description is applied to the main model's fitted
demand (calendar + season, `calendar_and_season_GW`). Then:

    actual  = what the real data shows
    model   = what the main model reproduces
    missed  = actual - model  (the main model's residual, described the same way)

and every one of them is regressed on the SAME calendar design. Because the
regression is linear, actual coefficient = model coefficient + missed
coefficient, so for every calendar effect we get "how much of it the main
model captures".

Check A  Do the calendar effects agree?           (level rows)
Check B  Has the main model left any calendar     (PC1..PC4 rows: missed
         pattern in the daily SHAPE?               coefficient should be ~0)
Check C  Is the hourly comparison fair?           (the PCA is half-hourly, the
                                                   main model hourly: compare
                                                   hourly-projected scores with
                                                   the PCA's own scores)

Used in the report: Appendix A.3 (cross-check: effects agree within 0.4 points,
missed effects 12 -> 2, the two remaining PC4 differences).

Inputs (looked for in this folder and processed/)
    pca_components.csv, calendar_coefficients.csv, daily_level_and_shape.csv
        from demand_shape_pca.py
    demand_components_2009_2019.csv
        from Non-weather-demand_v2.ipynb (needs the calendar_and_season_GW column)

Outputs (processed/cross_check/)
    cross_check_table.csv       every calendar term, every response
    cross_check_summary.txt     the printed results
    missed_by_year.png          main-model residual PC scores by year (trend check)
    clock_change_check.png      residual shape scores around the clock changes

Run:   python cross_check.py
Needs: pandas numpy statsmodels matplotlib
"""

from pathlib import Path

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
SEARCH = [HERE, HERE / "processed"]              # PCA outputs are in processed/, the notebook's
                                                 # demand_components file is next to the notebook
OUT_DIR = HERE / "processed" / "cross_check"
HAC_LAGS = 7                 # same as demand_shape_pca.py
FLAG_P = 0.01                # a missed effect is flagged if p < this ...
FLAG_SHARE = 0.10            # ... and it is more than 10 % of the real effect

# calendar terms compared (Fourier terms and the constant are controls only)
TERMS = ["trend", "mon", "fri", "sat", "sun", "bank_hol",
         "xmas_runup", "xmas_core", "xmas_between", "bst", "summer_hol"]
NICE = {"trend": "trend (per year)", "mon": "Monday", "fri": "Friday",
        "sat": "Saturday", "sun": "Sunday", "bank_hol": "bank holiday",
        "xmas_runup": "Christmas run-up", "xmas_core": "Christmas core",
        "xmas_between": "Christmas between", "bst": "BST (clocks forward)",
        "summer_hol": "summer holidays"}

report = []


def say(text=""):
    print(text)
    report.append(str(text))


def find(name):
    for folder in SEARCH:
        if (folder / name).exists():
            return folder / name
    raise FileNotFoundError(f"{name} not found in any of {[str(f) for f in SEARCH]}")


# =============================================================================
# 1. Load the checker (PCA) outputs
# =============================================================================
comps = pd.read_csv(find("pca_components.csv"))
coefs_pca = pd.read_csv(find("calendar_coefficients.csv"))
daily = pd.read_csv(find("daily_level_and_shape.csv"), parse_dates=["date"]).set_index("date")
pcs = [c for c in comps.columns if c.startswith("PC")]

# Hourly version of the half-hourly components: average each pair of
# half-hours. A day's half-hourly score is sum over 48 of (s - mean) x phi; with
# hourly data each hour stands for two half-hours, so
#     z  ~=  2 x sum over 24 hours of (s_h - mean_h) x phi_bar_h
phi_bar = comps[pcs].values.reshape(24, 2, len(pcs)).mean(axis=1)        # 24 x n
mean_bar = comps["mean_shape"].values.reshape(24, 2).mean(axis=1)         # 24

# the Fourier order K and summer choice the PCA script picked for each response
setup = {}
for resp, g in coefs_pca.groupby("response"):
    setup[resp] = {"K": int(g["term"].str.startswith("cos").sum()),
                   "summer": bool((g["term"] == "summer_hol").any())}

# =============================================================================
# 2. Load the main model's hourly output and build day x 24 matrices
# =============================================================================
comp_file = find("demand_components_2009_2019.csv")
hourly = pd.read_csv(comp_file)
if "calendar_and_season_GW" not in hourly.columns:
    raise ValueError("demand_components_2009_2019.csv has no calendar_and_season_GW column - "
                     "re-run the latest Non-weather-demand_v2.ipynb")

local = pd.to_datetime(hourly["time_utc"]).dt.tz_localize("UTC").dt.tz_convert("Europe/London")
hourly["date"] = local.dt.tz_localize(None).dt.normalize()
hourly["hour"] = local.dt.hour

# keep days with exactly 24 local hours (drops the clock-change days, as the PCA does)
per_day = hourly.groupby("date")["hour"].agg(["size", "nunique"])
full_days = per_day[(per_day["size"] == 24) & (per_day["nunique"] == 24)].index
hourly = hourly[hourly["date"].isin(full_days)]

Y = hourly.pivot_table(index="date", columns="hour", values="underlying_demand_GW")
F = hourly.pivot_table(index="date", columns="hour", values="calendar_and_season_GW")
days = Y.index.intersection(F.index).intersection(daily.index)
Y, F, cal = Y.loc[days], F.loc[days], daily.loc[days]
say(f"Main model file: {comp_file}")
say(f"Days compared: {len(days)} ({days.min().date()} to {days.max().date()})")


def level_and_scores(M):
    """Same split as demand_shape_pca.py, on hourly data."""
    lvl = np.log(M.mean(axis=1))
    shape = np.log(M).sub(lvl, axis=0)
    z = 2 * (shape.values - mean_bar) @ phi_bar
    return lvl, pd.DataFrame(z, index=M.index, columns=pcs)


lvl_y, z_y = level_and_scores(Y)     # actual
lvl_f, z_f = level_and_scores(F)     # main model (calendar + season)

# =============================================================================
# CHECK C  - is the hourly comparison fair?
# =============================================================================
say("\n=== CHECK C: hourly vs half-hourly description of the SAME real demand ===")
say("Correlation and slope between the PCA's own (half-hourly) values and the "
    "hourly re-computation. Close to 1 = the hourly comparison is fair.")
rows_c = []
for name, hourly_val in [("level", lvl_y)] + [(pc, z_y[pc]) for pc in pcs]:
    orig = cal[name]
    slope = np.polyfit(orig, hourly_val, 1)[0]
    rows_c.append({"response": name, "correlation": np.corrcoef(orig, hourly_val)[0, 1],
                   "slope": slope})
check_c = pd.DataFrame(rows_c).set_index("response")
say(check_c.round(3).to_string())

# =============================================================================
# CHECKS A and B - same calendar regression on actual, model and missed
# =============================================================================
def design(cal, K, summer):
    X = pd.DataFrame(index=cal.index)
    for j in range(1, K + 1):
        X[f"cos{j}"] = np.cos(2 * np.pi * j * cal["year_frac"])
        X[f"sin{j}"] = np.sin(2 * np.pi * j * cal["year_frac"])
    terms = [t for t in TERMS if t != "summer_hol" or summer]
    X[terms] = cal[terms]
    return sm.add_constant(X)


def fit(y, X):
    return sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})


rows = []
for name in ["level"] + pcs:
    K, summer = setup[name]["K"], setup[name]["summer"]
    X = design(cal, K, summer)
    y_act = lvl_y if name == "level" else z_y[name]
    y_mod = lvl_f if name == "level" else z_f[name]
    r_act, r_mod, r_mis = fit(y_act, X), fit(y_mod, X), fit(y_act - y_mod, X)
    pca_terms = coefs_pca[coefs_pca["response"] == name].set_index("term")["coef"]
    for t in [t for t in TERMS if t in X.columns]:
        rows.append({"response": name, "term": t,
                     "PCA_coef_halfhourly": pca_terms.get(t, np.nan),
                     "actual": r_act.params[t], "actual_p": r_act.pvalues[t],
                     "model": r_mod.params[t],
                     "missed": r_mis.params[t], "missed_p": r_mis.pvalues[t]})

table = pd.DataFrame(rows)
# % captured only means something when the real effect is clearly there; dividing by a
# near-zero real effect gives meaningless numbers like -665 %
table["captured_%"] = np.where(table["actual_p"] < 0.05, 100 * table["model"] / table["actual"], np.nan)

# size of the missed effect in DEMAND terms: a PC score change of z moves log demand at
# half-hour h by z x PC_k,h, i.e. about 100 z PC_k,h %. Report the largest over the day.
max_loading = {pc: np.abs(comps[pc].values).max() for pc in pcs}
peak_time = {pc: comps.loc[np.abs(comps[pc].values).argmax(), "local_time"] for pc in pcs}
table["missed_max_%_of_demand"] = [
    np.nan if r == "level" else 100 * abs(m) * max_loading[r]
    for r, m in zip(table["response"], table["missed"])]
table["at_time"] = [peak_time.get(r, "daily mean") for r in table["response"]]
table["flag"] = ((table["missed_p"] < FLAG_P)
                 & (table["missed"].abs() > FLAG_SHARE * table["actual"].abs()))

# ---- CHECK A: level, shown as % effects -------------------------------------
say("\n=== CHECK A: calendar effects on the daily LEVEL (% change vs a normal Tue-Thu) ===")
say("actual = the real data;  model = what the main model reproduces;  "
    "missed = actual - model")
lev = table[table["response"] == "level"].set_index("term")
pct = lambda c: (np.exp(c) - 1) * 100
check_a = pd.DataFrame({"effect": [NICE[t] for t in lev.index],
                        "PCA script %": pct(lev["PCA_coef_halfhourly"]).values,
                        "actual %": pct(lev["actual"]).values,
                        "main model %": pct(lev["model"]).values,
                        "missed (points)": (pct(lev["actual"]) - pct(lev["model"])).values,
                        "missed p": lev["missed_p"].values}, index=lev.index)
say(check_a.round(3).to_string(index=False))

# ---- CHECK B: shape scores --------------------------------------------------
say("\n=== CHECK B: calendar effects on the daily SHAPE (PC scores) ===")
say("If the main model captures the calendar, 'missed' is ~0 and 'captured %' ~100.")
for pc in pcs:
    t = table[table["response"] == pc].set_index("term")
    show = pd.DataFrame({"effect": [NICE[x] for x in t.index], "actual": t["actual"],
                         "main model": t["model"], "missed": t["missed"],
                         "missed p": t["missed_p"], "captured %": t["captured_%"],
                         "missed, max % of demand": t["missed_max_%_of_demand"],
                         "FLAG": np.where(t["flag"], "<--", "")})
    say(f"\n{pc}:")
    say(show.round(4).to_string(index=False))

# ---- summary of flags -------------------------------------------------------
say("\n=== WHAT THE MAIN MODEL MISSES (p < %.2f and more than %d%% of the real effect) ==="
    % (FLAG_P, FLAG_SHARE * 100))
flags = table[table["flag"]]
if flags.empty:
    say("Nothing: every calendar effect is captured.")
for _, r in flags.iterrows():
    size = ("" if np.isnan(r["missed_max_%_of_demand"]) else
            f" = at most {r['missed_max_%_of_demand']:.2f}% of demand (around {r['at_time']})")
    real = "" if r["actual_p"] < 0.05 else " [the real effect itself is not significant]"
    say(f"  {r['response']:5s} {NICE[r['term']]:22s} real {r['actual']:+.4f}, "
        f"model {r['model']:+.4f}, missed {r['missed']:+.4f}{size}{real}")
say("Read the size in demand terms, not as a % of the real effect: a % of a near-zero "
    "effect can look huge while the demand difference is tiny.")

# =============================================================================
# FIGURES
# =============================================================================
OUT_DIR.mkdir(parents=True, exist_ok=True)
missed = (z_y - z_f)
missed["level"] = lvl_y - lvl_f

# (1) missed scores by year: a slope here = a trend the main model misses
by_year = missed.groupby(missed.index.year).mean()
fig, axes = plt.subplots(1, len(pcs), figsize=(3.6 * len(pcs), 3.2), sharey=True)
for ax, pc in zip(np.atleast_1d(axes), pcs):
    ax.bar(by_year.index, by_year[pc], color="#2a78d6")
    ax.axhline(0, color="k", lw=0.8)
    ax.set_title(f"{pc}: missed score by year")
    ax.tick_params(axis="x", rotation=90)
np.atleast_1d(axes)[0].set_ylabel("Mean missed PC score")
fig.tight_layout(); fig.savefig(OUT_DIR / "missed_by_year.png", dpi=150); plt.close(fig)

# (2) missed shape around the clock changes: a jump = the darkness term does not
#     fully capture the clock-change effect the PCA found (BST on PC3/PC4)
def change_days(month):
    out = []
    for y in sorted(set(missed.index.year)):
        last = pd.Timestamp(y, month, 31)
        out.append(last - pd.Timedelta(days=(last.dayofweek - 6) % 7))   # last Sunday
    return out

fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, month, title in [(axes[0], 3, "Clocks go forward (March)"),
                         (axes[1], 10, "Clocks go back (October)")]:
    for i, pc in enumerate(pcs):
        prof = []
        for c in change_days(month):
            win = missed.loc[c - pd.Timedelta(days=14): c + pd.Timedelta(days=14), pc]
            prof.append(pd.Series(win.values, index=(win.index - c).days))
        mean_prof = pd.concat(prof, axis=1).mean(axis=1)
        ax.plot(mean_prof.index, mean_prof.values, marker=".", label=pc,
                color=["#2a78d6", "#eb6834", "#1baf7a", "#eda100"][i % 4])
    ax.axvline(0, color="grey", ls="--", lw=1)
    ax.axhline(0, color="k", lw=0.8)
    ax.set(title=title, xlabel="Days from the clock change")
axes[0].set_ylabel("Mean missed PC score")
axes[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(OUT_DIR / "clock_change_check.png", dpi=150); plt.close(fig)

table.to_csv(OUT_DIR / "cross_check_table.csv", index=False)
(OUT_DIR / "cross_check_summary.txt").write_text("\n".join(report))
print(f"\nSaved table, summary and figures in {OUT_DIR}/")
