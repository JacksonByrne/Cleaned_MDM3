from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D


DATA_FILE = "weather_and_demand_2009_19.csv"
DEMAND_COL = "underlying_MW"
UNDERLYING = "underlying_MW" #use this in the future
file_path = next(Path.cwd().rglob(DATA_FILE), None)
""" CHANGE TO UNDERLYING TOO"""
if file_path is None:
    raise FileNotFoundError(f"Couldn't find {DATA_FILE} under {Path.cwd()}")

WEATHER_VARS = {
    "temperature_2m_air":   "Air temperature (°C)",
    "wind_speed_10m":       "Wind speed (m/s)",
    "dewpoint_2m_temp":     "Dewpoint temperature (°C)",
    "precipitation_mm":     "Precipitation (mm)",
    "solar_radiation_W_m2": "Solar radiation (W/m²)",
    "HDD15_5":              "Heating degree hours (base 15.5 °C)",
    "CDD18":                "Cooling degree hours (base 18 °C)",
}

AWAKE_ONLY = {"solar_radiation_W_m2"}   # ~0 at night, so no bedtime line

# Polynomial degree per variable (1 = straight line). Demand vs temperature is
# U-shaped (heating when cold, some cooling when hot), so fit a quadratic curve.
DEGREE = {"temperature_2m_air": 2}
CMAP = plt.cm.viridis
ALPHA = 0.95            # 0.05 -> 95% bands
N_BAND_POINTS = 25      # points along x at which the band is saved to the CSV
# "prediction": range a single new hour's demand falls in (obs_ci_*)
# "confidence": uncertainty in the fitted line itself (mean_ci_*)
BAND_TYPE = "prediction"
# Prediction bands are wide and overlap, so only shade these years on the plot
# (None = shade every year). The CSV always has every year.
SHADE_YEARS = [2009, 2014, 2019]


def to_uk_clock(series):
    """Parse datetime_local to naive UK clock time, whether or not it has an offset."""
    t = pd.to_datetime(series, utc=True, errors="coerce")
    if t.isna().all():                       # no offsets in the strings
        return pd.to_datetime(series)
    return t.dt.tz_convert("Europe/London").dt.tz_localize(None)


def load():
    df = pd.read_csv(file_path)
    # "HDD15.5" isn't a valid name in a formula, so rename it
    df = df.rename(columns={"HDD15.5": "HDD15_5"})
    df["time_uk"] = to_uk_clock(df["datetime_local"])
    df = df.dropna(subset=["time_uk", DEMAND_COL])

    hour = df["time_uk"].dt.hour
    df["bedtime"] = ((hour >= 22) | (hour < 6)).astype(int)   # 22:00-06:00 UK time
    df["year"] = df["time_uk"].dt.year
    print(f"rows: {len(df)}, years: {df['year'].min()}-{df['year'].max()}")
    print(f"share of hours that are bedtime: {df['bedtime'].mean():.1%}")
    return df


def fit(formula, data):
    # HAC standard errors allow for correlation between neighbouring hours
    return smf.ols(formula, data=data).fit(cov_type="HAC", cov_kwds={"maxlags": 24})


def rhs(var):
    """Right-hand side of the formula: x, or x + x^2 + ... for nonlinear variables."""
    deg = DEGREE.get(var, 1)
    terms = [var] + [f"I({var} ** {k})" for k in range(2, deg + 1)]
    return "(" + " + ".join(terms) + ")" if deg > 1 else var


def curve_coefs(model, var, bed):
    """Polynomial coefficients [c0, c1, c2, ...] of the fitted curve for one group.

    Model: ND = sum_k b_k x^k + bedtime * sum_k d_k x^k, so the
    awake curve uses b_k and the asleep curve uses b_k + d_k.
    """
    deg = DEGREE.get(var, 1)
    names = ["Intercept", var] + [f"I({var} ** {k})" for k in range(2, deg + 1)]
    b = model.params
    coefs = [b[n] for n in names]
    if bed:
        inter = ["bedtime"] + [f"{n}:bedtime" for n in names[1:]]
        coefs = [c + b[n] for c, n in zip(coefs, inter)]
    return np.array(coefs)


def curve_coef_ci(model, var, bed, alpha=ALPHA):
    """Confidence interval for each coefficient of one group's curve: [(low, high), ...].

    Asleep coefficients are sums (e.g. b1 + b3), so each is tested as a contrast.
    """
    deg = DEGREE.get(var, 1)
    names = ["Intercept", var] + [f"I({var} ** {k})" for k in range(2, deg + 1)]
    params = list(model.params.index)
    out = []
    for n in names:
        R = np.zeros(len(params))
        R[params.index(n)] = 1
        if bed:
            R[params.index("bedtime" if n == "Intercept" else f"{n}:bedtime")] = 1
        low, high = np.asarray(model.t_test(R).conf_int(alpha=alpha))[0]
        out.append((low, high))
    return out


def format_equation(coefs, var):
    parts = [f"{coefs[0]:,.0f}"]
    for k, c in enumerate(coefs[1:], start=1):
        term = var if k == 1 else f"{var}^{k}"
        parts.append(f"{'+' if c >= 0 else '-'} {abs(c):,.2f} × {term}")
    return f"{DEMAND_COL} = " + " ".join(parts)


def main():
    df = load()
    years = sorted(df["year"].unique())
    norm = Normalize(vmin=min(years), vmax=max(years))
    rows = []
    compare = []   # linear vs quadratic fit quality for temperature
    bands = []     # confidence band points along each fitted line

    n_panels = len(WEATHER_VARS) + 1                  # +1 for the legend panel
    ncols = 4
    nrows = int(np.ceil(n_panels / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4.5 * nrows))
    axes = axes.ravel()

    lo, hi = df[DEMAND_COL].quantile([0.001, 0.999])
    pad = 0.05 * (hi - lo)

    for ax, (var, label) in zip(axes, WEATHER_VARS.items()):
        if var not in df.columns:
            ax.set_title(f"{label}\n(column missing)")
            continue
        awake_only = var in AWAKE_ONLY

        # Light background scatter of a sample of all hours (all years)
        sample = df.sample(min(len(df), 30000), random_state=0)
        ax.scatter(sample[var], sample[DEMAND_COL], s=2, alpha=0.08,
                   color="grey", rasterized=True)

        band_lo, band_hi = lo, hi   # widen y-axis so shaded bands aren't cut off
        for yr in years:
            d = df[df["year"] == yr].dropna(subset=[var])
            if awake_only:
                d = d[d["bedtime"] == 0]
                model = fit(f"{DEMAND_COL} ~ {rhs(var)}", d)
            else:
                model = fit(f"{DEMAND_COL} ~ {rhs(var)} * bedtime", d)

            # For nonlinear variables, compare against the straight-line model
            if DEGREE.get(var, 1) > 1:
                lin = fit(f"{DEMAND_COL} ~ {var} * bedtime", d)
                compare.append({"year": yr, "R2_linear": lin.rsquared,
                                "R2_quadratic": model.rsquared,
                                "AIC_linear": lin.aic, "AIC_quadratic": model.aic})

            colour = CMAP(norm(yr))
            groups = ["Awake"] if awake_only else ["Awake", "Asleep"]
            for group in groups:
                bed = group == "Asleep"
                coefs = curve_coefs(model, var, bed)
                sub = d[d["bedtime"] == bed]
                xs = np.linspace(sub[var].quantile(0.01), sub[var].quantile(0.99), 80)

                # 95% band: prediction interval (obs_ci_*) or confidence band (mean_ci_*)
                pred = model.get_prediction(
                    pd.DataFrame({var: xs, "bedtime": int(bed)})
                ).summary_frame(alpha=ALPHA)
                low_col, high_col = (("obs_ci_lower", "obs_ci_upper")
                                    if BAND_TYPE == "prediction"
                                    else ("mean_ci_lower", "mean_ci_upper"))
                ax.plot(xs, pred["mean"], color=colour, linewidth=1.6,
                        linestyle="-" if group == "Awake" else "--")
                if SHADE_YEARS is None or yr in SHADE_YEARS:
                    band_lo = min(band_lo, pred[low_col].min())
                    band_hi = max(band_hi, pred[high_col].max())
                    ax.fill_between(xs, pred[low_col], pred[high_col], color=colour,
                                    alpha=0.12 if BAND_TYPE == "prediction" else 0.2,
                                    linewidth=0)
                    if BAND_TYPE == "prediction":
                        for edge in (low_col, high_col):
                            ax.plot(xs, pred[edge], color=colour, linewidth=0.8,
                                    linestyle="-" if group == "Awake" else "--", alpha=0.7)

                # Save the band at N_BAND_POINTS evenly spaced x values
                xs_csv = np.linspace(xs[0], xs[-1], N_BAND_POINTS)
                pred_csv = model.get_prediction(
                    pd.DataFrame({var: xs_csv, "bedtime": int(bed)})
                ).summary_frame(alpha=ALPHA)
                eq_text = format_equation(coefs, var)
                for x, (_, p) in zip(xs_csv, pred_csv.iterrows()):
                    bands.append({"variable": var, "year": yr, "group": group,
                                "equation": eq_text, "x": x,
                                "fitted_MW": p["mean"],
                                "pi_lower_MW": p["obs_ci_lower"],
                                "pi_upper_MW": p["obs_ci_upper"],
                                "pi_half_width_MW": (p["obs_ci_upper"] - p["obs_ci_lower"]) / 2,
                                "ci_lower_MW": p["mean_ci_lower"],
                                "ci_upper_MW": p["mean_ci_upper"],
                                "ci_half_width_MW": (p["mean_ci_upper"] - p["mean_ci_lower"]) / 2})
                half_ci = (pred["mean_ci_upper"] - pred["mean_ci_lower"]) / 2
                half_pi = (pred["obs_ci_upper"] - pred["obs_ci_lower"]) / 2
                row = {"variable": var, "year": yr, "group": group,
                    "intercept": coefs[0], "slope": coefs[1],
                    "quad": coefs[2] if len(coefs) > 2 else np.nan,
                    "R_squared": model.rsquared, "n_hours": len(sub),
                    "equation": eq_text,
                    "x_min": xs[0], "x_max": xs[-1],
                    "pi_half_width_mean_MW": half_pi.mean(),
                    "pi_half_width_max_MW": half_pi.max(),
                    "ci_half_width_mean_MW": half_ci.mean(),
                    "ci_half_width_max_MW": half_ci.max()}
                # 95% CI for each coefficient of this group's line
                ci = curve_coef_ci(model, var, bed)
                row["intercept_lo"], row["intercept_hi"] = ci[0]
                row["slope_lo"], row["slope_hi"] = ci[1]
                if len(ci) > 2:
                    row["quad_lo"], row["quad_hi"] = ci[2]
                # Temperature at which the fitted curve bottoms out (min demand)
                if len(coefs) == 3 and coefs[2] > 0:
                    row["min_demand_temp"] = -coefs[1] / (2 * coefs[2])
                rows.append(row)

        ax.set_xlabel(label)
        ax.set_ylabel(f"National demand (MW) [{DEMAND_COL}]")
        title = label.split(" (")[0]
        if DEGREE.get(var, 1) == 2:
            title += "  (quadratic fit)"
        ax.set_title(title)
        ax.set_ylim(band_lo - pad, band_hi + pad)
        ax.grid(alpha=0.3)

    # Legend + year colour bar in the spare panel(s)
    for ax in axes[len(WEATHER_VARS):]:
        ax.axis("off")
    leg_ax = axes[len(WEATHER_VARS)]
    leg_ax.legend(handles=[
        Line2D([], [], color="k", lw=2, ls="-", label="Awake (06:00-22:00)"),
        Line2D([], [], color="k", lw=2, ls="--", label="Asleep (22:00-06:00)"),
        Line2D([], [], color="grey", marker="o", ls="", alpha=0.5, label="Hourly data (sample)"),
    ], loc="upper center", fontsize=11, frameon=False)
    leg_ax.text(0.5, 0.42, "Solar: awake line only\n(no sunlight at bedtime)",
                ha="center", va="center", fontsize=10, transform=leg_ax.transAxes)
    cbar = fig.colorbar(ScalarMappable(norm=norm, cmap=CMAP), ax=leg_ax,
                        orientation="horizontal", fraction=0.12, pad=0.02)
    cbar.set_label("Year")
    cbar.set_ticks(years[::2] if len(years) > 6 else years)

    fig.suptitle(f"UK electricity demand vs weather: one fitted line per year "
                f"({min(years)}-{max(years)}), awake vs bedtime, "
                f"shaded = {100 * (1 - ALPHA):.0f}% {BAND_TYPE} "
                f"{'interval' if BAND_TYPE == 'prediction' else 'band'}"
                + (f" ({', '.join(map(str, SHADE_YEARS))})" if SHADE_YEARS else ""), fontsize=15)
    fig.tight_layout()
    fig.savefig("regression_by_year_2009_19.png", dpi=150)
    print("Plot saved to regression_by_year_2009_19.png")

    # Equation table: one row per variable x year x group
    eq = pd.DataFrame(rows)
    eq.to_csv("by_year_line_equations.csv", index=False)
    print("Equations + 95% coefficient CIs saved to by_year_line_equations.csv")

    # Same lines, one row per x point, with the 95% confidence band
    band = pd.DataFrame(bands)
    band.to_csv("by_year_prediction_bands.csv", index=False)
    print("95% prediction intervals (pi_*) and confidence bands (ci_*) "
          "saved to by_year_prediction_bands.csv")

    # Quick view of how each slope changes over the years
    slopes = eq.pivot_table(index="year", columns=["variable", "group"], values="slope")
    print("\n===== Slope by year (MW per unit) =====")
    print(slopes.round(1).to_string())
    print("(for the quadratic temperature curve, 'slope' is the gradient at 0 °C)")

    PRINT_VARS = ["temperature_2m_air", "dewpoint_2m_temp",
                  "solar_radiation_W_m2", "HDD15_5"]
    for var in PRINT_VARS:
        sub = eq[eq["variable"] == var]
        if sub.empty:
            continue
        print(f"\n===== {WEATHER_VARS[var]}: fitted equations by year (95% CI) =====")
        for r in sub.itertuples():
            tmin = getattr(r, "min_demand_temp", np.nan)
            extra = f"   min demand at {tmin:.1f} °C" if pd.notna(tmin) else ""
            print(f"{r.year} {r.group:6s} {r.equation}   "
                  f"slope [{r.slope_lo:,.2f}, {r.slope_hi:,.2f}]   "
                  f"95% PI ±{r.pi_half_width_mean_MW:,.0f} MW   (R² = {r.R_squared:.3f}){extra}")
    if compare:
        cmp = pd.DataFrame(compare)
        cmp["R2_gain"] = cmp["R2_quadratic"] - cmp["R2_linear"]
        cmp["AIC_drop"] = cmp["AIC_linear"] - cmp["AIC_quadratic"]
        print("\n===== Air temperature: linear vs quadratic =====")
        print(cmp.round(4).to_string(index=False))
        cmp.to_csv("temperature_linear_vs_quadratic.csv", index=False)
    plt.show()


if __name__ == "__main__":
    main()