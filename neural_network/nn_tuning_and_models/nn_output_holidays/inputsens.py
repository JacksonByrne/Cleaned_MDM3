import sys, numpy as np, pandas as pd, torch
import demand_nn_holidays as m   # after fixing TAR/GET typo
from pathlib import Path
HERE = Path(__file__).resolve().parent                 # nn_output_holidays/
DATA = "merged_weather_demand.csv"
CKPT = "model_train2009-2017_val2018_test2019.pt"
TEST_YEARS = [2019]

ck = torch.load(CKPT, map_location="cpu", weights_only=False)
feats = ck["features"]
df, _ = m.load_data(DATA, calendar_features=True)
te = df[df["year"].isin(TEST_YEARS)].reset_index(drop=True)

net = m.DemandNet(len(feats), ck["hidden"], 0.0, ck["activation"])
net.load_state_dict(ck["state_dict"]); net.eval()

trend = ck["trend_slope"] * te["year"].values + ck["trend_intercept"]
y = te[m.TARGET].values

def predict(frame):
    x = (frame[feats].values - ck["x_mu"]) / ck["x_sd"]
    with torch.no_grad():
        z = net(torch.tensor(x, dtype=torch.float32)).numpy()
    return z * ck["y_sd"] + ck["y_mu"] + trend

base = predict(te)
rmse = lambda p: float(np.sqrt(np.mean((p - y) ** 2)))
print("baseline RMSE", rmse(base))

# 1) One-at-a-time real-unit perturbations
def hdd_adj(f, dT):
    f["HDD15.5"] = (f["HDD15.5"]
        + np.maximum(15.5 - (te["temperature_2m_air"] + dT), 0)
        - np.maximum(15.5 - te["temperature_2m_air"], 0))

rows = []
tests = {
    "temp +1C (HDD+dewpoint follow)": ("temp", 1.0),
    "temp -1C (HDD+dewpoint follow)": ("temp", -1.0),
    "temp +1C only (others fixed)":   ("temp_only", 1.0),
    "wind +1 m/s": ("wind_speed_10m", 1.0),
    "wind -1 m/s": ("wind_speed_10m", -1.0),
    "precip +1 mm": ("precipitation_mm", 1.0),
    "dewpoint +1C only": ("dewpoint_2m_temp", 1.0),
}
for name, (col, d) in tests.items():
    f = te.copy()
    if col == "temp":
        f["temperature_2m_air"] += d; f["dewpoint_2m_temp"] += d; hdd_adj(f, d)
    elif col == "temp_only":
        f["temperature_2m_air"] += d
    else:
        f[col] += d
        if col == "precipitation_mm": f[col] = f[col].clip(lower=0)
    dp = predict(f) - base
    rows.append((name, dp.mean(), np.abs(dp).mean(), dp.std()))
print(pd.DataFrame(rows, columns=["perturbation", "mean_dGW", "mean_abs_dGW", "std_dGW"]).round(3).to_string(index=False))

# 2) Permutation importance (RMSE increase), weather and calendar groups
rng = np.random.default_rng(0)
groups = {
    "weather (all)": ["temperature_2m_air", "wind_speed_10m", "precipitation_mm", "dewpoint_2m_temp", "HDD15.5"],
    "temperature block": ["temperature_2m_air", "dewpoint_2m_temp", "HDD15.5"],
    "wind": ["wind_speed_10m"], "precip": ["precipitation_mm"],
    "solar cap": ["embedded_solar_cap_MW"],
    "hour": ["hour_sin", "hour_cos", "asleep"],
    "holidays": [c for c in feats if c.startswith("is_")],
    "dow/doy": ["dow_sin", "dow_cos", "doy_sin", "doy_cos"],
}
out = []
for g, cols in groups.items():
    d = []
    for _ in range(5):
        f = te.copy(); idx = rng.permutation(len(f))
        f[cols] = f[cols].values[idx]
        d.append(rmse(predict(f)) - rmse(base))
    out.append((g, np.mean(d)))
print(pd.DataFrame(out, columns=["group", "dRMSE_GW"]).sort_values("dRMSE_GW", ascending=False).round(3).to_string(index=False))

# 3) Error by weather regime
te["err"] = base - y
for col in ["temperature_2m_air", "wind_speed_10m", "precipitation_mm"]:
    b = pd.qcut(te[col], 5, duplicates="drop")
    print(col); print(te.groupby(b, observed=True)["err"].agg(bias="mean", rmse=lambda s: np.sqrt((s**2).mean())).round(3))
te["rain"] = te["precipitation_mm"] > 0
print(te.groupby("rain")["err"].agg(bias="mean", rmse=lambda s: np.sqrt((s**2).mean())).round(3))