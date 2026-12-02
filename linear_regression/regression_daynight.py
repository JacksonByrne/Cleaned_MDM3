import pandas as pd
import statsmodels.formula.api as smf
 
WEATHER_FILE = "weather_and_demand.csv"
DEMAND_FILE = "demand_2016_1h.csv"
 
# Monthly sunrise / sunset for London, UK clock time (24-hour)
SUN_TIMES = {
    1:  ("07:57", "16:22"),
    2:  ("07:12", "17:16"),
    3:  ("06:12", "18:06"),
    4:  ("06:02", "19:58"),
    5:  ("05:06", "20:47"),
    6:  ("04:40", "21:21"),
    7:  ("04:59", "21:13"),
    8:  ("05:44", "20:25"),
    9:  ("06:33", "19:17"),
    10: ("07:22", "18:09"),
    11: ("07:16", "16:13"),
    12: ("07:57", "15:53"),
}
 
 
def load_weather_uk_time():
    """Convert the weather file's UTC timestamps to UK clock time (GMT/BST)."""
    w = pd.read_csv(WEATHER_FILE, parse_dates=["time"])
    w["time"] = (
        w["time"].dt.tz_localize("UTC").dt.tz_convert("Europe/London").dt.tz_localize(None)
    )
    # On 30 Oct the clocks went back, so two UTC hours both become 01:00 UK time.
    # The demand file merges that hour into one row, so average the weather to match.
    w = w.groupby("time", as_index=False).mean()
    return w
 
 
def load_and_merge():
    weather = load_weather_uk_time()
    demand = pd.read_csv(DEMAND_FILE, parse_dates=["datetime_local"])
    demand = demand[["datetime_local", "ND_MW"]].rename(columns={"datetime_local": "time"})
    df = weather.merge(demand, on="time", how="inner")
 
    # Sanity check: the weather file's own demand column should now match ND_MW
    match = (df["National_demand_Mwh"] - df["ND_MW"]).abs().lt(1).mean()
    print(f"merged rows: {len(df)} | hours where both demand columns agree: {match:.1%}")
    return df.drop(columns="National_demand_Mwh")
 
 
def to_minutes(hhmm):
    h, m = hhmm.split(":")
    return int(h) * 60 + int(m)
 
 
def add_night_dummies(df):
    # Each hour's midpoint (timestamps are already UK clock time)
    mid_local = df["time"] + pd.Timedelta(minutes=30)
    minute_of_day = mid_local.dt.hour * 60 + mid_local.dt.minute
    month = mid_local.dt.month
 
    df["sunrise_min"] = month.map({m: to_minutes(r) for m, (r, s) in SUN_TIMES.items()})
    df["sunset_min"] = month.map({m: to_minutes(s) for m, (r, s) in SUN_TIMES.items()})
 
    # Day = sunrise to sunset; night = everything else
    df["night"] = (
        (minute_of_day < df["sunrise_min"]) | (minute_of_day >= df["sunset_min"])
    ).astype(int)
 
    # Fixed-hours version (19:00-07:00 UK time), kept for comparison
    df["night_fixed"] = ((mid_local.dt.hour >= 19) | (mid_local.dt.hour < 7)).astype(int)
    return df.drop(columns=["sunrise_min", "sunset_min"])
 
 
def fit(formula, df):
    # HAC standard errors allow for correlation between neighbouring hours
    return smf.ols(formula, data=df).fit(cov_type="HAC", cov_kwds={"maxlags": 24})
 
 
def main():
    df = add_night_dummies(load_and_merge())
 
    print(f"share of hours that are night (monthly sun times): {df['night'].mean():.1%}")
    disagree = (df["night"] != df["night_fixed"]).mean()
    print(f"hours classified differently from fixed 19:00-07:00: {disagree:.1%}")
 
    weather_terms = "wind_speed_10m + precipitation_mm"
    models = {
        "sun, dummy only":       f"ND_MW ~ temperature_2m_air + {weather_terms} + night",
        "sun, interaction":      f"ND_MW ~ temperature_2m_air * night + {weather_terms}",
        "fixed, interaction":    f"ND_MW ~ temperature_2m_air * night_fixed + {weather_terms}",
        "both dummies":          f"ND_MW ~ temperature_2m_air + {weather_terms} + night_fixed + night",
    }
    results = {name: fit(f, df) for name, f in models.items()}
 
    for name, res in results.items():
        print(f"\n===== {name} =====")
        print(res.summary().tables[1])
        print(f"R-squared: {res.rsquared:.3f}")
 
    b = results["sun, interaction"].params
    print(f"\nTemperature slope by day:   {b['temperature_2m_air']:.1f} MW per degC")
    print(f"Temperature slope at night: "
          f"{b['temperature_2m_air'] + b['temperature_2m_air:night']:.1f} MW per degC")
 
    df.to_csv("merged_with_night_2016.csv", index=False)
 
    plot_regression(df, results["sun, interaction"])
    plot_all_weather(df)
 
 
def plot_regression(df, model, filename="regression_plot.png"):
    """Demand vs temperature, day and night points, with the fitted regression lines.
    Wind speed and precipitation are held at their averages for the lines."""
    import matplotlib.pyplot as plt
    import numpy as np
 
    temps = np.linspace(df["temperature_2m_air"].min(), df["temperature_2m_air"].max(), 100)
    styles = {0: ("Day", "#E8A33D"), 1: ("Night", "#3D5A99")}
 
    fig, ax = plt.subplots(figsize=(10, 6))
    for night, (label, colour) in styles.items():
        sub = df[df["night"] == night]
        ax.scatter(sub["temperature_2m_air"], sub["ND_MW"], s=4, alpha=0.25,
                   color=colour, label=f"{label} (hourly data)")
 
        grid = pd.DataFrame({
            "temperature_2m_air": temps,
            "night": night,
            "wind_speed_10m": df["wind_speed_10m"].mean(),
            "precipitation_mm": df["precipitation_mm"].mean(),
        })
        ax.plot(temps, model.predict(grid), color=colour, linewidth=3,
                label=f"{label} fitted line")
 
    ax.set_xlabel("Air temperature (°C)")
    ax.set_ylabel("National demand (MW)")
    ax.set_title(f"UK electricity demand vs temperature, day and night (2016)\n"
                 f"Regression R² = {model.rsquared:.3f}")
    ax.legend(markerscale=4)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(filename, dpi=150)
    print(f"\nPlot saved to {filename}")
    plt.show()
 
 
WEATHER_VARS = {
    "temperature_2m_air":   "Air temperature (°C)",
    "wind_speed_10m":       "Wind speed (m/s)",
    "dewpoint_2m_temp":     "Dewpoint temperature (°C)",
    "precipitation_mm":     "Precipitation (mm)",
    "solar_radiation_W_m2": "Solar radiation (W/m²)",
}
 
 
def plot_all_weather(df, filename="regression_all_weather.png"):
    """One panel per weather variable: demand vs that variable, day and night,
    each with its own regression  ND_MW ~ variable * night."""
    import matplotlib.pyplot as plt
    import numpy as np
 
    styles = {0: ("Day", "#E8A33D"), 1: ("Night", "#3D5A99")}
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))
    axes = axes.ravel()
 
    print("\n===== One regression per weather variable: ND_MW ~ variable * night =====")
    for ax, (var, label) in zip(axes, WEATHER_VARS.items()):
        # Solar radiation is ~0 at night, so a night slope is meaningless:
        # fit it on daytime hours only.
        day_only = var == "solar_radiation_W_m2"
        if day_only:
            model = fit(f"ND_MW ~ {var}", df[df["night"] == 0])
            b = model.params
            print(f"{var:22s}  day slope {b[var]:10.1f}   (daytime hours only)"
                  f"{'':33s}R² {model.rsquared:.3f}")
        else:
            model = fit(f"ND_MW ~ {var} * night", df)
            b = model.params
            print(f"{var:22s}  day slope {b[var]:10.1f}   night slope {b[var] + b[f'{var}:night']:10.1f}"
                  f"   night shift {b['night']:9.0f} MW   R² {model.rsquared:.3f}")
 
        for night, (name, colour) in styles.items():
            sub = df[df["night"] == night]
            ax.scatter(sub[var], sub["ND_MW"], s=3, alpha=0.2, color=colour,
                       label=f"{name} (hourly data)")
            if day_only and night == 1:
                continue
            # Draw each line only over the range of data it was fitted to
            xs = np.linspace(sub[var].min(), sub[var].max(), 100)
            pred = model.predict(pd.DataFrame({var: xs, "night": night}))
            ax.plot(xs, pred, color=colour, linewidth=3, label=f"{name} fitted line")
 
        ax.set_xlabel(label)
        ax.set_ylabel("National demand (MW)")
        title = f"{label.split(' (')[0]}  (R² = {model.rsquared:.3f})"
        ax.set_title(title + ("\nday line only: no sunlight at night" if day_only else ""))
        ax.set_ylim(15000, 52000)
        ax.grid(alpha=0.3)
 
    # Use the empty sixth panel for the legend
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].axis("off")
    axes[-1].legend(handles, labels, loc="center", markerscale=5, fontsize=12)
 
    fig.suptitle("UK electricity demand vs each weather variable, day and night (2016)",
                 fontsize=15)
    fig.tight_layout()
    fig.savefig('daynight_reg', dpi=150)
    print(f"Plot saved to {'daynight_reg'}")
    plt.show()
 
 
if __name__ == "__main__":
    main()
 