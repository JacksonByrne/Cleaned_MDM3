import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path

PRED = "test_predictions_train2009-2017_val2018_test2019.csv"
TREND = "trend_check_train2009-2017_val2018_test2019.csv"
OUT = Path("figs"); OUT.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "axes.grid": True, "grid.alpha": .3,
                     "axes.spines.top": False, "axes.spines.right": False})
BLUE, ORANGE = "#1f77b4", "#ff7f0e"

# ---------- load ----------
df = pd.read_csv(PRED)
tcol = next(c for c in df.columns if "time" in c.lower() or "date" in c.lower())
acol = next(c for c in df.columns if "act" in c.lower())
pcol = next(c for c in df.columns if "pred" in c.lower())
df[tcol] = pd.to_datetime(df[tcol])
df = df.sort_values(tcol).set_index(tcol)
df = df.rename(columns={acol: "actual", pcol: "pred"})
df["err"] = df.pred - df.actual
df["abs_err"] = df.err.abs()
df["ape"] = df.abs_err / df.actual * 100
df["hour"], df["dow"], df["month"] = df.index.hour, df.index.dayofweek, df.index.month
df["weekend"] = df.dow >= 5

def metrics(d):
    rmse = np.sqrt((d.err**2).mean()); mae = d.abs_err.mean()
    r2 = 1 - (d.err**2).sum() / ((d.actual - d.actual.mean())**2).sum()
    return rmse, mae, d.ape.mean(), r2
rmse, mae, mape, r2 = metrics(df)

def save(name):
    plt.tight_layout(); plt.savefig(OUT / f"{name}.png", bbox_inches="tight"); plt.close()

# ---------- baselines (persistence) ----------
s = df.actual
base = pd.DataFrame({
    "Model": df.pred,
    "Same hour yesterday": s.shift(24),
    "Same hour last week": s.shift(168),
}).dropna()
y = s.loc[base.index]
rows = []
for k in base:
    e = base[k] - y
    rows.append([k, np.sqrt((e**2).mean()), e.abs().mean(),
                 (e.abs() / y).mean() * 100, 1 - (e**2).sum() / ((y - y.mean())**2).sum()])
bt = pd.DataFrame(rows, columns=["Model", "RMSE_GW", "MAE_GW", "MAPE_%", "R2"]).round(4)
bt.to_csv(OUT / "baseline_table.csv", index=False)
with open(OUT / "baseline_table.tex", "w") as f:
    f.write(bt.to_latex(index=False, float_format="%.3f"))

# 1 baseline bar chart
fig, ax = plt.subplots(1, 3, figsize=(11, 3.2))
for a, m in zip(ax, ["RMSE_GW", "MAE_GW", "MAPE_%"]):
    a.bar(bt.Model, bt[m], color=[ORANGE, "grey", "lightgrey"])
    a.set_title(m); a.tick_params(axis="x", rotation=25)
    for i, v in enumerate(bt[m]): a.text(i, v, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
save("01_baseline_comparison")

# 2 KPI tiles
fig, ax = plt.subplots(1, 4, figsize=(10, 2))
for a, (lab, v) in zip(ax, [("RMSE (GW)", f"{rmse:.3f}"), ("MAE (GW)", f"{mae:.3f}"),
                            ("MAPE (%)", f"{mape:.2f}"), ("R²", f"{r2:.3f}")]):
    a.axis("off"); a.add_patch(plt.Rectangle((0, 0), 1, 1, color="#24476b", transform=a.transAxes))
    a.text(.5, .58, v, ha="center", va="center", color="white", fontsize=22, weight="bold", transform=a.transAxes)
    a.text(.5, .18, lab, ha="center", va="center", color="white", fontsize=10, transform=a.transAxes)
save("02_kpi_tiles")

# 3 hexbin predicted vs actual
fig, ax = plt.subplots(figsize=(5, 5))
hb = ax.hexbin(df.actual, df.pred, gridsize=60, bins="log", cmap="viridis", mincnt=1)
lim = [df.actual.min(), df.actual.max()]; ax.plot(lim, lim, "r--", lw=1)
ax.set(xlabel="Actual (GW)", ylabel="Predicted (GW)", title="Predicted vs actual (test 2019)")
ax.text(.05, .92, f"R² = {r2:.3f}\nRMSE = {rmse:.2f} GW", transform=ax.transAxes, va="top",
        bbox=dict(fc="white", alpha=.8))
plt.colorbar(hb, label="log10(count)"); save("03_hexbin_scatter")

# 4 forecast weeks (winter / spring / summer / autumn) with error shading
weeks = ["2019-01-01", "2019-04-15", "2019-07-15", "2019-10-14"]
fig, axs = plt.subplots(2, 2, figsize=(12, 6))
for a, w in zip(axs.ravel(), weeks):
    d = df.loc[w: pd.Timestamp(w) + pd.Timedelta(days=7)]
    if d.empty: a.set_title(f"{w}: no data"); continue
    a.plot(d.index, d.actual, color=BLUE, label="Actual")
    a.plot(d.index, d.pred, color=ORANGE, label="Predicted")
    a.fill_between(d.index, d.actual, d.pred, color="grey", alpha=.25)
    a.set_title(f"Week from {w}"); a.set_ylabel("GW"); a.tick_params(axis="x", rotation=25)
axs[0, 0].legend(); save("04_forecast_weeks")

# 5 residual diagnostics
fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
ax[0].hist(df.err, bins=80, color=BLUE, alpha=.8); ax[0].axvline(0, c="r", ls="--")
ax[0].set(title=f"Residuals (mean {df.err.mean():.2f}, sd {df.err.std():.2f} GW)", xlabel="Pred − actual (GW)")
ax[1].scatter(df.actual, df.err, s=2, alpha=.2); ax[1].axhline(0, c="r", ls="--")
ax[1].set(title="Residual vs actual demand", xlabel="Actual (GW)", ylabel="Error (GW)")
ax[2].scatter(df.pred, df.err, s=2, alpha=.2, c=ORANGE); ax[2].axhline(0, c="r", ls="--")
ax[2].set(title="Residual vs predicted", xlabel="Predicted (GW)")
save("05_residuals")

# 6 Q-Q plot and error CDF
from scipy import stats
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
stats.probplot(df.err, dist="norm", plot=ax[0]); ax[0].set_title("Residual Q–Q plot")
xs = np.sort(df.abs_err); ax[1].plot(xs, np.arange(1, len(xs) + 1) / len(xs) * 100)
for q in (50, 90, 95):
    v = np.percentile(df.abs_err, q); ax[1].axvline(v, ls=":", c="grey")
    ax[1].text(v, q - 8, f"P{q}={v:.2f}", rotation=90, fontsize=8)
ax[1].set(title="Cumulative distribution of |error|", xlabel="|Error| (GW)", ylabel="% of hours")
save("06_qq_and_error_cdf")

# 7 error by hour (RMSE bars + box plot)
g = df.groupby("hour").err
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
ax[0].bar(g.apply(lambda x: np.sqrt((x**2).mean())).index, g.apply(lambda x: np.sqrt((x**2).mean())), color=BLUE)
ax[0].set(title="RMSE by hour of day", xlabel="Hour", ylabel="GW")
df.boxplot(column="err", by="hour", ax=ax[1], showfliers=False, grid=False)
ax[1].axhline(0, c="r", ls="--"); ax[1].set(title="Error distribution by hour", xlabel="Hour", ylabel="GW")
plt.suptitle(""); save("07_error_by_hour")

# 8 month x hour heatmap of MAPE and bias
for val, cmap, title, fn in [("ape", "magma_r", "MAPE (%) by month and hour", "08a_heatmap_mape"),
                             ("err", "RdBu_r", "Mean error (GW), pred − actual", "08b_heatmap_bias")]:
    pv = df.pivot_table(index="month", columns="hour", values=val, aggfunc="mean")
    fig, ax = plt.subplots(figsize=(10, 4))
    kw = dict(vmin=-abs(pv.values).max(), vmax=abs(pv.values).max()) if val == "err" else {}
    im = ax.imshow(pv, aspect="auto", cmap=cmap, **kw); plt.colorbar(im)
    ax.set_xticks(range(24)); ax.set_xticklabels(pv.columns)
    ax.set_yticks(range(len(pv))); ax.set_yticklabels(pv.index)
    ax.set(title=title, xlabel="Hour", ylabel="Month"); ax.grid(False); save(fn)

# 9 monthly metrics + weekday/weekend
mm = df.groupby("month").apply(lambda d: pd.Series(dict(zip(["RMSE_GW", "MAE_GW", "MAPE_%", "R2"], metrics(d)))))
mm.round(3).to_csv(OUT / "monthly_metrics.csv")
fig, ax = plt.subplots(1, 2, figsize=(12, 3.8))
mm["RMSE_GW"].plot.bar(ax=ax[0], color=BLUE, title="RMSE by month (GW)", rot=0)
wd = df.groupby("dow").abs_err.mean(); wd.index = ["Mon","Tue","Wed","Thu","Fri","Sat","Sun"]
wd.plot.bar(ax=ax[1], color=ORANGE, title="MAE by day of week (GW)", rot=0)
save("09_monthly_and_weekday")

# 10 peak-demand focus (top 5% of hours)
thr = df.actual.quantile(.95); pk = df[df.actual >= thr]
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ax[0].scatter(pk.actual, pk.pred, s=6, alpha=.5); ax[0].plot([thr, pk.actual.max()], [thr, pk.actual.max()], "r--")
ax[0].set(title=f"Peak hours (≥{thr:.1f} GW): bias {pk.err.mean():+.2f} GW", xlabel="Actual", ylabel="Predicted")
ax[1].hist(pk.err, bins=40, color=ORANGE); ax[1].axvline(0, c="r", ls="--"); ax[1].set(title="Peak residuals", xlabel="GW")
save("10_peak_analysis")

# 11 daily and rolling overview of the whole test year
daily = df[["actual", "pred"]].resample("D").mean()
fig, ax = plt.subplots(figsize=(11, 3.5))
ax.plot(daily.index, daily.actual, color=BLUE, label="Actual (daily mean)")
ax.plot(daily.index, daily.pred, color=ORANGE, label="Predicted (daily mean)")
ax.set(ylabel="GW", title="Daily mean demand across 2019"); ax.legend(); save("11_daily_overview")

# 12 rolling 7-day error
r = df.err.rolling(24 * 7).apply(lambda x: np.sqrt((x**2).mean()), raw=True)
fig, ax = plt.subplots(figsize=(11, 3)); ax.plot(r.index, r, color="purple")
ax.set(title="Rolling 7-day RMSE", ylabel="GW"); save("12_rolling_rmse")

# 13 average daily profile, actual vs predicted
prof = df.groupby(["weekend", "hour"])[["actual", "pred"]].mean()
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5), sharey=True)
for a, (flag, lab) in zip(ax, [(False, "Weekday"), (True, "Weekend")]):
    p = prof.loc[flag]; a.plot(p.index, p.actual, color=BLUE, label="Actual")
    a.plot(p.index, p.pred, color=ORANGE, label="Predicted"); a.set_title(f"{lab} mean daily profile"); a.set_xlabel("Hour")
ax[0].set_ylabel("GW"); ax[0].legend(); save("13_daily_profiles")

# 14 detrending figure (before/after, with slope)
try:
    tr = pd.read_csv(TREND); print("trend columns:", list(tr.columns))
    yc = next(c for c in tr.columns if "year" in c.lower())
    num = [c for c in tr.columns if c != yc]
    raw = next((c for c in num if "raw" in c.lower()), num[0])
    det = next((c for c in num if "detr" in c.lower()), num[-1])
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6), sharex=True)
    ax[0].plot(tr[yc], tr[raw], "o-", color=BLUE); ax[0].set(title="Raw annual mean", ylabel="GW", xlabel="Year")
    ax[1].plot(tr[yc], tr[det], "s-", color="green"); ax[1].set(title="Detrended annual mean", xlabel="Year")
    sl = np.polyfit(tr[yc], tr[raw], 1)[0]
    ax[0].text(.05, .08, f"Slope ≈ {sl:.2f} GW/yr", transform=ax[0].transAxes)
    save("14_detrending")
except Exception as e:
    print("Skipped trend plot:", e)

print(bt.to_string(index=False)); print("Saved to", OUT.resolve())