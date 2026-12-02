"""
demand_shape_pca.py
===================

MDM3 - shape of GB electricity demand within the day.

STEP 1  Shape PCA
    * one row per day, 48 half-hourly values of UNDERLYING demand (local time)
    * split each day into
          level   M_d     = log( mean of the day's 48 values )
          shape   s_{d,h} = log(y_{d,h}) - M_d           (log of demand / daily mean)
    * PCA on the shapes of NORMAL days only (no bank holidays / Christmas)
    * holidays and Christmas are then PROJECTED onto those components

STEP 2  Calendar regression
    * for the level M_d and for each PC score z_{d,k}, regress on:
          Fourier seasonal terms (number of harmonics K chosen by BIC)
          long-term trend (years since 2009)
          day-of-week dummies (Mon, Fri, Sat, Sun; baseline = Tue-Thu)
          bank holiday dummy, three Christmas dummies
          BST dummy (clocks forward: sunset is an hour later on the clock)
    * standard errors are HAC (Newey-West) because the errors are autocorrelated

Used in the report: Appendix A.3 (PCA, Figure 24: figures/components.pdf) and the
summer-holiday BIC change in Appendix A.4. cross_check.py and shape_2025_check.py
use this file's outputs.

OUTPUTS (processed/)
    daily_level_and_shape.csv  - every day's level, PC scores, calendar flags,
                                 calendar fit and residual
    pca_components.csv         - mean shape and components, so a day can be rebuilt:
        log y_{d,h} = M_d + mean_shape_h + sum_k z_{d,k} * PC_k,h
    (see rebuild_profile() below)
Clock-change days (46 or 50 half-hours) are left out, as they do not fit 48 columns.

Run:   python demand_shape_pca.py
Needs: pandas numpy scikit-learn statsmodels matplotlib holidays
       (pip install holidays   if it is missing)
"""

from pathlib import Path

import holidays                       # official UK bank holiday dates
import matplotlib
matplotlib.use("Agg")                 # draw figures to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm          # regression with HAC standard errors
from sklearn.decomposition import PCA

# =============================================================================
# SETTINGS - change these if your folders / years are different
# =============================================================================
HERE = Path(__file__).resolve().parent   # paths are relative to this script's folder
DATA_DIR = HERE / "NESO_CSV_data"     # folder with demanddata_2009.csv ... 2019
YEARS = range(2009, 2020)             # 2009-2019 inclusive (stops before COVID)
OUT_DIR = HERE / "processed"          # results (csv files) go here
FIG_DIR = HERE / "figures"            # figures go here
N_COMPONENTS = None                   # None = keep enough PCs for 90 % of variance
VARIANCE_TARGET = 0.90                # used only when N_COMPONENTS is None
MAX_HARMONICS = 4                     # BIC chooses K from 0 .. MAX_HARMONICS
HAC_LAGS = 7                          # Newey-West lags: one week of daily data
# School summer holidays (England, approximate): (month, day) start and end.
# Exact dates vary by year and council, and Scotland breaks up in late June,
# so this is an approximation - say so in the report.
SUMMER_START = (7, 21)                # 21 July
SUMMER_END = (8, 31)                  # 31 August

OUT_DIR.mkdir(exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# STEP 1a  Load the NESO data and build underlying demand
# =============================================================================
def load_neso(years):
    """Read the yearly NESO files and return one long table of half-hours."""
    frames = []
    for year in years:
        df = pd.read_csv(DATA_DIR / f"demanddata_{year}.csv")
        # NESO date formats differ between years ("2016-01-01", "01-JAN-2009"),
        # "mixed" lets pandas work out each one
        df["date"] = pd.to_datetime(df["SETTLEMENT_DATE"], format="mixed").dt.normalize()
        # safety check: every date in the file should belong to that year
        assert (df["date"].dt.year == year).all(), f"date parsing problem in {year}"
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)

    # Underlying demand = what consumers actually use
    #   ND (transmission demand) + embedded wind + embedded solar
    # (ND has embedded generation subtracted, which is itself weather-driven)
    df["underlying_mw"] = (df["ND"]
                           + df["EMBEDDED_WIND_GENERATION"]
                           + df["EMBEDDED_SOLAR_GENERATION"])
    df["underlying_gw"] = df["underlying_mw"] / 1000          # MW -> GW
    return df[["date", "SETTLEMENT_PERIOD", "underlying_gw"]]


# =============================================================================
# STEP 1b  Turn the long table into a day x 48 matrix
# =============================================================================
def make_day_matrix(long):
    """One row per day, one column per settlement period (1-48), local time."""
    # Settlement period 1 starts at LOCAL midnight, so the columns are local
    # clock times - which is what people's routines follow.
    # Clock-change days have 46 (March) or 50 (October) periods, so they don't
    # fit a 48-column shape. We drop them (2 days a year) - say so in the report.
    n_periods = long.groupby("date")["SETTLEMENT_PERIOD"].transform("count")
    dropped = long.loc[n_periods != 48, "date"].unique()
    long = long[n_periods == 48]

    # pivot: rows = dates, columns = periods 1..48, values = demand in GW
    Y = long.pivot_table(index="date", columns="SETTLEMENT_PERIOD",
                         values="underlying_gw", aggfunc="first")

    # drop any day with missing or non-positive values (log needs y > 0)
    bad = Y.isna().any(axis=1) | (Y <= 0).any(axis=1)
    Y = Y[~bad]

    print(f"Days kept: {len(Y)}  |  dropped: {len(dropped)} clock-change "
          f"days, {bad.sum()} days with missing/invalid data")
    return Y


# =============================================================================
# STEP 1c  Split each day into LEVEL and SHAPE
# =============================================================================
def level_and_shape(Y):
    """
    level  M_d     = log( mean_h y_{d,h} )         one number per day
    shape  s_{d,h} = log y_{d,h} - M_d             48 numbers per day
    exp(s_{d,h}) is "this half-hour as a fraction of the day's average",
    e.g. exp(s) = 1.3 means 30 % above the day's mean.
    """
    mean_gw = Y.mean(axis=1)                    # ordinary daily average, GW
    level = np.log(mean_gw)                     # M_d
    shape = np.log(Y).sub(level, axis=0)        # subtract M_d from every column
    return mean_gw, level, shape


# =============================================================================
# Calendar information for every day
# =============================================================================
def calendar_flags(dates):
    """Day of week, bank holiday, Christmas periods and BST for each date."""
    cal = pd.DataFrame(index=dates)
    dow = dates.dayofweek                       # Monday = 0 ... Sunday = 6
    cal["dow"] = dow

    # --- Christmas, split into three periods (same definitions as the main model) ----
    md = list(zip(dates.month, dates.day))      # (month, day) pairs
    core = {(12, 25), (12, 26), (1, 1)}                         # shut-down days
    runup = {(12, d) for d in range(19, 24)}                    # 19-23 Dec
    between = {(12, 24)} | {(12, d) for d in range(27, 32)} | {(1, 2)}
    cal["xmas_core"] = [int(x in core) for x in md]
    cal["xmas_runup"] = [int(x in runup) for x in md]
    cal["xmas_between"] = [int(x in between) for x in md]
    in_xmas = cal[["xmas_core", "xmas_runup", "xmas_between"]].sum(axis=1) > 0

    # --- bank holidays (England), EXCLUDING anything already in Christmas ----
    # holidays.UK includes substitute days and one-offs (2011 royal wedding,
    # 2012 Jubilee). Christmas/Boxing/New Year are covered by the Christmas
    # dummies, so they are removed here to avoid counting them twice.
    uk = holidays.UK(subdiv="ENG", years=sorted(set(dates.year)))
    is_bh = np.array([d in uk for d in dates.date])
    cal["bank_hol"] = (is_bh & ~in_xmas.values).astype(int)

    # --- school summer holidays: 1 from SUMMER_START to SUMMER_END ----------
    # (month, day) tuples compare in order, e.g. (7, 21) <= (8, 3) <= (8, 31).
    # Summer days still count as "normal" days for the PCA (they are ordinary
    # days, not one-off extremes); the dummy only enters the regression.
    cal["summer_hol"] = [int(SUMMER_START <= x <= SUMMER_END) for x in md]

    # --- day-of-week dummies; baseline (all zero) = Tuesday-Thursday --------
    cal["mon"] = (dow == 0).astype(int)
    cal["fri"] = (dow == 4).astype(int)
    cal["sat"] = (dow == 5).astype(int)
    cal["sun"] = (dow == 6).astype(int)

    # --- BST: 1 when clocks are forward (UTC+1). Sunset jumps an hour later
    # on the clock at the change, which shifts the evening peak's shape.
    noon = (dates + pd.Timedelta(hours=12)).tz_localize("Europe/London")
    cal["bst"] = [int(t.utcoffset() == pd.Timedelta(hours=1)) for t in noon]

    # --- time variables for the Fourier terms and the trend -----------------
    days_in_year = np.where(dates.is_leap_year, 366, 365)
    cal["year_frac"] = (dates.dayofyear - 1) / days_in_year      # 0 -> 1 over a year
    cal["trend"] = (dates - pd.Timestamp("2009-01-01")).days / 365.25   # years since 2009

    # "normal" day = no bank holiday and not in any Christmas period.
    # The PCA is fitted on these only, so a few extreme days can't bend it.
    cal["normal_day"] = ((cal["bank_hol"] == 0) & ~in_xmas).astype(int)
    return cal


# =============================================================================
# STEP 1d  PCA on the shapes of normal days, then project every day
# =============================================================================
def fit_shape_pca(shape, cal):
    normal = cal["normal_day"] == 1

    # sklearn's PCA subtracts the column means (the average shape) itself.
    # We do NOT divide by the standard deviation: all 48 columns are in the
    # same units, and scaling would blow up the noise at quiet night hours.
    pca_full = PCA().fit(shape[normal].values)
    cumvar = np.cumsum(pca_full.explained_variance_ratio_)

    if N_COMPONENTS is None:
        n = int(np.searchsorted(cumvar, VARIANCE_TARGET) + 1)   # first n reaching target
        n = min(max(n, 2), 6)                                   # keep 2-6
    else:
        n = N_COMPONENTS
    print(f"Keeping {n} components: {cumvar[n-1]:.1%} of shape variance (normal days)")

    pca = PCA(n_components=n).fit(shape[normal].values)

    # PCA signs are arbitrary (+phi with score z is the same as -phi with -z).
    # Fix them so each component's biggest loading is positive - then the
    # signs are the same every time the script is run.
    flip = np.sign(pca.components_[np.arange(n), np.abs(pca.components_).argmax(axis=1)])
    pca.components_ *= flip[:, None]

    # Project EVERY day (holidays and Christmas included) onto the components:
    # z_{d,k} = (s_d - mean_shape) . phi_k   - their scores are measured on the
    # shapes learned from normal days.
    scores = pd.DataFrame(pca.transform(shape.values), index=shape.index,
                          columns=[f"PC{k+1}" for k in range(n)])
    return pca, pca_full, scores


# =============================================================================
# STEP 2  Calendar regression for the level and for each PC score
# =============================================================================
def design_matrix(cal, K, summer=False):
    """Calendar regressors with K Fourier harmonics (+ summer dummy if asked)."""
    X = pd.DataFrame(index=cal.index)
    for j in range(1, K + 1):                   # seasonal cycle as sin/cos waves
        X[f"cos{j}"] = np.cos(2 * np.pi * j * cal["year_frac"])
        X[f"sin{j}"] = np.sin(2 * np.pi * j * cal["year_frac"])
    X[["trend", "mon", "fri", "sat", "sun", "bank_hol",
       "xmas_runup", "xmas_core", "xmas_between", "bst"]] = cal[
        ["trend", "mon", "fri", "sat", "sun", "bank_hol",
         "xmas_runup", "xmas_core", "xmas_between", "bst"]]
    if summer:
        X["summer_hol"] = cal["summer_hol"]
    return sm.add_constant(X)                   # intercept = Tue-Thu, no holiday


def calendar_regression(y, cal, name):
    """Choose K and whether to include the summer dummy by BIC,
    refit with HAC standard errors, return fit + tables."""
    bic_rows = []
    for K in range(0, MAX_HARMONICS + 1):
        for summer in (False, True):            # every K, with and without summer
            res = sm.OLS(y, design_matrix(cal, K, summer)).fit()
            bic_rows.append({"response": name, "K": K, "summer_hol": summer,
                             "BIC": res.bic, "R2": res.rsquared})
    bic = pd.DataFrame(bic_rows)
    best = bic.loc[bic["BIC"].idxmin()]          # lowest BIC wins
    K_best, summer_best = int(best["K"]), bool(best["summer_hol"])

    # BIC change from adding the summer dummy at the chosen K
    # (negative = summer dummy improves the model; below -10 = very strong)
    at_K = bic[bic["K"] == K_best].set_index("summer_hol")["BIC"]
    d_bic = at_K[True] - at_K[False]

    # Final fit. The coefficients are the same as plain OLS; only the standard
    # errors change: HAC (Newey-West) allows for errors that run in multi-day
    # spells (cold/mild weather), which plain OLS would treat as independent.
    X = design_matrix(cal, K_best, summer_best)
    res = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": HAC_LAGS})

    coefs = pd.DataFrame({"response": name, "term": res.params.index,
                          "coef": res.params.values, "se_HAC": res.bse.values,
                          "p_value": res.pvalues.values})
    print(f"  {name:6s}: K = {K_best},  summer dummy = {summer_best} "
          f"(BIC change {d_bic:+.1f}),  R2 = {res.rsquared:.3f}")
    return res.fittedvalues, y - res.fittedvalues, coefs, bic


# =============================================================================
# FIGURES
# =============================================================================
TIMES = [f"{(p-1)//2:02d}:{30*((p-1)%2):02d}" for p in range(1, 49)]  # 00:00..23:30
DOW_NAMES = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]


def plot_scree(pca_full):
    v = pca_full.explained_variance_ratio_[:10]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(range(1, 11), v * 100, label="each component")
    ax.plot(range(1, 11), np.cumsum(v) * 100, "o-", color="k", label="cumulative")
    ax.set(xlabel="Component", ylabel="% of shape variance",
           title="Scree plot (normal days)")
    ax.legend(); fig.tight_layout(); fig.savefig(FIG_DIR / "scree.png", dpi=150)
    plt.close(fig)


# What each component means (from the results) - used in the figure titles.
# If the PCA ever keeps a different number of components, the titles fall back
# to "PCk (x%)".
PC_MEANINGS = ["working vs non-working day", "winter vs summer lighting",
               "evening peak size and clock change", "evening peak timing"]


def plot_components(pca, scores, cal):
    """Each component shown as: mean shape, and mean shape +/- 2 SD of its score.
    Plotted as exp(.) so the y-axis is 'demand / daily mean'.
    Line styles differ (solid / dashed / dotted) so it also reads in black and white."""
    normal = cal["normal_day"] == 1
    n = pca.n_components_
    ncols = 2 if n > 1 else 1
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(10, 3.6 * nrows),
                             sharex=True, sharey=True)
    axes = np.atleast_1d(axes).ravel()
    x = np.arange(48) / 2                       # hours since local midnight (0, 0.5, ... 23.5)
    for k in range(n):
        ax = axes[k]
        sd = scores.loc[normal, f"PC{k+1}"].std()
        phi = pca.components_[k]
        ax.plot(x, np.exp(pca.mean_), color="black", lw=2, label="mean shape")
        ax.plot(x, np.exp(pca.mean_ + 2 * sd * phi), color="#d62728", lw=1.8,
                linestyle="--", label="+2 SD")
        ax.plot(x, np.exp(pca.mean_ - 2 * sd * phi), color="#1f77b4", lw=1.8,
                linestyle=":", label="\u22122 SD")
        meaning = f": {PC_MEANINGS[k]}" if n == 4 else ""
        ax.set_title(f"PC{k+1} ({pca.explained_variance_ratio_[k]:.1%}){meaning}", fontsize=12)
        ax.set_xlim(0, 23.5)                    # lines start on the y-axis
        ax.set_xticks(range(0, 24, 4))
        ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 4)])
        ax.tick_params(labelsize=11)
        ax.grid(axis="y", color="#e1e0d9", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    for ax in axes[n:]:                         # hide any unused panel
        ax.set_visible(False)
    for ax in axes[(nrows - 1) * ncols:n]:      # x label on the bottom row only
        ax.set_xlabel("Local time", fontsize=12)
    for ax in axes[::ncols][:nrows]:            # y label on the left column only
        ax.set_ylabel("Demand / daily mean", fontsize=12)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIG_DIR / "components.png", dpi=200)
    fig.savefig(FIG_DIR / "components.pdf", bbox_inches="tight")
    plt.close(fig)


def plot_scores_by_weekday(scores, cal):
    normal = cal["normal_day"] == 1
    n = scores.shape[1]
    fig, axes = plt.subplots(1, n, figsize=(4 * n, 3.5))
    for k, ax in enumerate(np.atleast_1d(axes)):
        data = [scores.loc[normal & (cal["dow"] == d), f"PC{k+1}"] for d in range(7)]
        ax.boxplot(data, showfliers=False)
        ax.set_xticks(range(1, 8)); ax.set_xticklabels(DOW_NAMES)   # works on any matplotlib version
        ax.set_title(f"PC{k+1} score by day (normal days)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "scores_by_weekday.png", dpi=150)
    plt.close(fig)


def plot_scores_through_year(scores, cal):
    n = scores.shape[1]
    fig, axes = plt.subplots(n, 1, figsize=(9, 2.6 * n), sharex=True)
    years = sorted(set(cal.index.year))
    colours = plt.cm.viridis(np.linspace(0, 1, len(years)))
    for k, ax in enumerate(np.atleast_1d(axes)):
        for y, c in zip(years, colours):
            m = cal.index.year == y
            # 7-day rolling mean smooths out the weekday wobble
            ax.plot(cal.index[m].dayofyear,
                    scores.loc[m, f"PC{k+1}"].rolling(7, center=True).mean(),
                    color=c, lw=0.8, label=str(y))
        ax.set_ylabel(f"PC{k+1} score")
    np.atleast_1d(axes)[0].legend(ncol=6, fontsize=7)
    np.atleast_1d(axes)[-1].set_xlabel("Day of year (7-day mean)")
    fig.tight_layout(); fig.savefig(FIG_DIR / "scores_through_year.png", dpi=150)
    plt.close(fig)


def plot_pc1_pc2(scores, cal):
    fig, ax = plt.subplots(figsize=(6, 5))
    normal = cal["normal_day"] == 1
    weekend = cal["dow"] >= 5
    ax.scatter(scores.loc[normal & ~weekend, "PC1"], scores.loc[normal & ~weekend, "PC2"],
               s=3, alpha=0.3, label="weekday")
    ax.scatter(scores.loc[normal & weekend, "PC1"], scores.loc[normal & weekend, "PC2"],
               s=3, alpha=0.3, label="weekend")
    ax.scatter(scores.loc[cal["bank_hol"] == 1, "PC1"], scores.loc[cal["bank_hol"] == 1, "PC2"],
               s=18, marker="^", color="k", label="bank holiday")
    ax.scatter(scores.loc[cal["xmas_core"] == 1, "PC1"], scores.loc[cal["xmas_core"] == 1, "PC2"],
               s=25, marker="*", color="C3", label="Christmas core")
    ax.set(xlabel="PC1 score", ylabel="PC2 score",
           title="Holidays projected onto normal-day components")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(FIG_DIR / "pc1_vs_pc2.png", dpi=150); plt.close(fig)


# =============================================================================
# Rebuilding demand from level + scores (for checking, and for the group)
# =============================================================================
def rebuild_profile(level, z, mean_shape, components):
    """
    Demand (GW) for one day from its level and PC scores:
        y_h = exp( M_d + mean_shape_h + sum_k z_k * PC_k,h )
    level:  M_d (one number);   z: array of the day's scores (length n)
    Only exact if ALL components are kept; with n components it is the
    PCA approximation. Use it to turn predicted level/scores back into GW.
    """
    return np.exp(level + mean_shape + z @ components)


# =============================================================================
# MAIN
# =============================================================================
def main():
    # ---- STEP 1 -------------------------------------------------------------
    long = load_neso(YEARS)
    Y = make_day_matrix(long)
    mean_gw, level, shape = level_and_shape(Y)
    cal = calendar_flags(Y.index)

    pca, pca_full, scores = fit_shape_pca(shape, cal)

    # how well n components rebuild the real half-hourly demand (in GW)
    Y_hat = np.vstack([rebuild_profile(level.iloc[i], scores.values[i],
                                       pca.mean_, pca.components_)
                       for i in range(len(Y))])
    err = Y.values - Y_hat
    print(f"Rebuild check with {pca.n_components_} PCs: RMSE = "
          f"{np.sqrt((err**2).mean()):.3f} GW, mean abs % error = "
          f"{(np.abs(err) / Y.values).mean():.2%}")

    # ---- STEP 2 -------------------------------------------------------------
    print("Calendar regressions:")
    daily = pd.DataFrame({"mean_gw": mean_gw, "level": level}).join(scores).join(cal)
    all_coefs, all_bic = [], []
    for name in ["level"] + list(scores.columns):
        fit, resid, coefs, bic = calendar_regression(daily[name], cal, name)
        daily[f"{name}_calendar_fit"] = fit         # what the calendar explains
        daily[f"{name}_resid"] = resid              # what's left -> weather (step 3)
        all_coefs.append(coefs); all_bic.append(bic)

    # ---- SAVE ---------------------------------------------------------------
    daily.index.name = "date"
    daily.to_csv(OUT_DIR / "daily_level_and_shape.csv")

    comps = pd.DataFrame(pca.components_.T, columns=scores.columns)
    comps.insert(0, "mean_shape", pca.mean_)
    comps.insert(0, "local_time", TIMES)
    comps.insert(0, "settlement_period", range(1, 49))
    comps.to_csv(OUT_DIR / "pca_components.csv", index=False)

    pd.DataFrame({"component": range(1, len(pca_full.explained_variance_ratio_) + 1),
                  "variance_ratio": pca_full.explained_variance_ratio_,
                  "cumulative": np.cumsum(pca_full.explained_variance_ratio_)}
                 ).to_csv(OUT_DIR / "pca_explained_variance.csv", index=False)

    pd.concat(all_coefs).to_csv(OUT_DIR / "calendar_coefficients.csv", index=False)
    pd.concat(all_bic).to_csv(OUT_DIR / "bic_fourier_choice.csv", index=False)

    # ---- FIGURES ------------------------------------------------------------
    plot_scree(pca_full)
    plot_components(pca, scores, cal)
    plot_scores_by_weekday(scores, cal)
    plot_scores_through_year(scores, cal)
    plot_pc1_pc2(scores, cal)
    print(f"Done. Results in {OUT_DIR}/, figures in {FIG_DIR}/")


if __name__ == "__main__":
    main()
