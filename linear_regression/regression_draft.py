import pandas as pd
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
 
# loading the data 
df = pd.read_csv("weather_and_demand.csv", parse_dates=["time"])
df = df.rename(columns={
    "temperature_2m_air": "temp",
    "precipitation_mm": "precip",
    "wind_speed_10m": "wind",
    "dewpoint_2m_temp": "dewpoint",
    "solar_radiation_W_m2": "solar",
    "National_demand_Mwh": "demand",
})
 
# variables - means apart from rain which is sum
VARIABLES = {
    "temp": ("Temperature (°C)", "mean"),
    "precip": ("Precipitation (mm)", "sum"),
    "wind": ("Wind speed (m/s)", "mean"),
    "dewpoint": ("Dew point (°C)", "mean"),
    "solar": ("Solar radiation (W/m²)", "mean"),
}
 
 
def run_regression(var, label, daily_agg, row_axes):
    """Fit the hourly and daily models for one variable and draw them on one row of the figure."""
    print("=" * 70)
    print(f"DEMAND vs {label.upper()}")
    print("=" * 70)
 
    # hourly model:  demand = a + b * var
    model = smf.ols(f"demand ~ {var}", data=df).fit()
    print(model.summary())
    print(f"\nHourly: demand = {model.params['Intercept']:.0f} + "
          f"({model.params[var]:.1f}) * {var},  R^2 = {model.rsquared:.3f}")
 
    # daily model (demand always averaged; weather variable mean or sum)
    daily = df.set_index("time").resample("D").agg({var: daily_agg, "demand": "mean"})
    daily_model = smf.ols(f"demand ~ {var}", data=daily).fit()
    print(f"Daily:  demand = {daily_model.params['Intercept']:.0f} + "
          f"({daily_model.params[var]:.1f}) * {var},  R^2 = {daily_model.rsquared:.3f}, "
          f"p = {daily_model.pvalues[var]:.3g}\n")
 
    # plot data and fitted lines on this variable's row of the big figure
    daily_label = label.replace("(mm)", "(mm per day)") if daily_agg == "sum" else label
    for ax, data, m, size, xlab in [
        (row_axes[0], df, model, 2, label),
        (row_axes[1], daily, daily_model, 10, daily_label),
    ]:
        ax.scatter(data[var], data["demand"], s=size, alpha=0.35, color="#2a78d6")
        xs = pd.Series([data[var].min(), data[var].max()])
        ax.plot(xs, m.params["Intercept"] + m.params[var] * xs, color="#eb6834", lw=2.5)
        ax.text(0.97, 0.95,
                f"y = {m.params['Intercept']:.0f} {m.params[var]:+.1f}x\nR² = {m.rsquared:.2f}",
                transform=ax.transAxes, ha="right", va="top", fontsize=9,
                bbox=dict(facecolor="white", edgecolor="#cccccc", alpha=0.9))
        ax.set_xlabel(xlab)
        ax.set_ylabel("Demand (MWh)")
        ax.grid(alpha=0.3)
 
    return {
        "variable": label,
        "hourly_slope": model.params[var],
        "hourly_R2": model.rsquared,
        "hourly_p": model.pvalues[var],
        "daily_slope": daily_model.params[var],
        "daily_R2": daily_model.rsquared,
        "daily_p": daily_model.pvalues[var],
    }
 
 
n = len(VARIABLES)
fig, axes = plt.subplots(n, 2, figsize=(12, 3.6 * n))
axes[0, 0].set_title("Hourly (8,784 points)", fontsize=13)
axes[0, 1].set_title("Daily (366 points)", fontsize=13)
 
results = [run_regression(var, label, agg, axes[i])
           for i, (var, (label, agg)) in enumerate(VARIABLES.items())]
 
fig.suptitle("National electricity demand vs weather variables, 2016 (simple linear regressions)",
             fontsize=14)
fig.tight_layout(rect=[0, 0, 1, 0.98])
fig.savefig("all_weather_regressions.png", dpi=150)
print("Saved figure to all_weather_regressions.png\n")
 
# summary table
#summary = pd.DataFrame(results).sort_values("daily_R2", ascending=False)
#pd.set_option("display.width", 120)
#print("=" * 70)
#print("SUMMARY (sorted by daily R^2)")
#print("=" * 70)
#print(summary.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
#summary.to_csv("regression_summary.csv", index=False)
#print("\nSaved table to regression_summary.csv")