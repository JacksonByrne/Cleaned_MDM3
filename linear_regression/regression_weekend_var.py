import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt

# loading data 
df = pd.read_csv("weather_and_demand.csv", parse_dates=["time"])
df = df.rename(columns={
    "temperature_2m_air": "temp",
    "precipitation_mm": "precip",
    "wind_speed_10m": "wind",
    "dewpoint_2m_temp": "dewpoint",
    "solar_radiation_W_m2": "solar",
    "National_demand_Mwh": "demand",
})

variables = {
    "temp": ("Temperature (°C)", "mean"),
    "precip": ("Precipitation (mm)", "sum"),
    "wind": ("Wind speed (m/s)", "mean"),
    "dewpoint": ("Dew point (°C)", "mean"),
    "solar": ("Solar radiation (W/m²)", "mean"),
}

# making weekend dummy variable 

# setting weekends as weekends 
df["weekend"] = (df["time"].dt.dayofweek >= 5).astype(int)

def plot_panel(ax, data, var, model, size, xlabel):

    a = model.params["Intercept"]
    b = model.params[var]
    c = model.params["weekend"]
    xs = pd.Series([data[var].min(), data[var].max()])

    for w, colour, name in [(0, "#2a78d6", "Weekday"), (1, "#eb6834", "Weekend")]:
        subset = data[data["weekend"] == w]
        ax.scatter(subset[var], subset["demand"], s=size, alpha=0.35, color=colour, label=name)
        ax.plot(xs, a + b * xs + c * w, color=colour, lw=2.5)

    ax.text(0.97, 0.95,
            f"y = {a:.0f} {b:+.1f}x {c:+.0f}×weekend\nR² = {model.rsquared:.2f}",
            transform=ax.transAxes, ha="right", va="top", fontsize=9,
            bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.9))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Demand (MWh)")
    ax.grid(alpha=0.3)

def run_regression(var, label, daily_agg, row_axes):

    # hourly model 
    hourly_plain = smf.ols(f"demand ~ {var}", data=df).fit()
    hourly_weekend = smf.ols(f"demand ~ {var} + weekend", data=df).fit()

    # daily data
    daily = df.set_index("time").resample("D").agg({var: daily_agg, "demand": "mean"})
    daily["weekend"] = (daily.index.dayofweek >= 5).astype(int)

    # daily model
    daily_plain = smf.ols(f"demand ~ {var}", data=daily).fit()
    daily_weekend = smf.ols(f"demand ~ {var} + weekend", data=daily).fit()
    print(daily_weekend.summary())

    for name, plain, withw in [("Hourly", hourly_plain, hourly_weekend),
                               ("Daily ", daily_plain, daily_weekend)]:
        print(f"{name}: demand = {withw.params['Intercept']:.0f} + ({withw.params[var]:.1f}) * {var}"
              f" + ({withw.params['weekend']:.0f}) * weekend   "
              f"R^2 {plain.rsquared:.3f} -> {withw.rsquared:.3f}")
    print()

    # plotting 
    daily_label = label.replace("(mm)", "(mm per day)") if daily_agg == "sum" else label
    plot_panel(row_axes[0], df, var, hourly_weekend, 2, label)
    plot_panel(row_axes[1], daily, var, daily_weekend, 10, daily_label)

    return {
        "variable": label,
        "hourly_R2_without_weekend": hourly_plain.rsquared,
        "hourly_R2_with_weekend": hourly_weekend.rsquared,
        "daily_R2_without_weekend": daily_plain.rsquared,
        "daily_R2_with_weekend": daily_weekend.rsquared,
        "daily_slope_b": daily_weekend.params[var],
        "daily_weekend_c": daily_weekend.params["weekend"],
        "daily_p_variable": daily_weekend.pvalues[var],
    }

n = len(variables)
fig, axes = plt.subplots(n, 2, figsize=(12, 3.6 * n), layout='constrained')
axes[0, 0].set_title("Hourly (8,784 points)", fontsize=13)
axes[0, 1].set_title("Daily (366 points)", fontsize=13)
 
results = [run_regression(var, label, agg, axes[i])
           for i, (var, (label, agg)) in enumerate(variables.items())]
 
# One shared legend at the bottom of the figure
handles, labels = axes[0, 0].get_legend_handles_labels()
fig.legend(handles, labels, loc="outside lower center", ncol=2, markerscale=6,
           frameon=False, fontsize=11)
 
fig.suptitle("Electricity demand vs weather variables with a weekend dummy, 2016", fontsize=14)
fig.savefig("weekend_dummy_all_weather.png", dpi=150)
#fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.show()

pd.set_option("display.width", 160)

plt.show()