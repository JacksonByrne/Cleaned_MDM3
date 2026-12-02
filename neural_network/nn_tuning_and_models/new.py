import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import torch
def r2_score(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    ss_res = ((y_true - y_pred) ** 2).sum()          # squared errors of the model
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()   # total variation around the mean
    return 1 - ss_res / ss_tot

import demand_nn_holidays as dn   # your script; reuses its data loading and model

# ---- 1. Load the data and the trained model ----
DATA = "merged_weather_demand.csv"
OUT = Path("nn_output_holidays")
LABEL = "train2009-2017_val2018_test2019"
meta = json.load(open(OUT / "metrics.json"))
a = Namespace(**meta["args"])

df, feats = dn.load_data(DATA, a.calendar_features)      # feats now includes holiday flags
ckpt = torch.load(OUT / f"model_{LABEL}.pt", weights_only=False)
feats = ckpt["features"]                                   # use the features the model was trained on

model = dn.DemandNet(len(feats), ckpt["hidden"], 0.0, ckpt["activation"])
model.load_state_dict(ckpt["state_dict"])
model.eval()

te = df[df["year"].isin(a.test_years)]
xs, ys = dn.Scaler(), dn.Scaler()
xs.mu, xs.sd = ckpt["x_mu"], ckpt["x_sd"]
ys.mu, ys.sd = ckpt["y_mu"], ckpt["y_sd"]
trend = ckpt["trend_slope"] * te["year"].values + ckpt["trend_intercept"]

X = xs.transform(te[feats].values)
y = te[dn.TARGET].values

# ---- 2. Define the groups (edit to taste) ----
weather = ["temperature_2m_air", "wind_speed_10m", "precipitation_mm",
           "dewpoint_2m_temp", "HDD15.5"]                  # solar CAPACITY is not weather
w_idx = [feats.index(c) for c in weather if c in feats]
t_idx = [i for i in range(len(feats)) if i not in w_idx]  # time, calendar, holidays, solar capacity

rng = np.random.default_rng(0)

def score(shuffled_idx, repeats=10):
    """R^2 on the test set when the columns in shuffled_idx are shuffled together."""
    out = []
    for _ in range(repeats if shuffled_idx else 1):
        Xp = X.copy()
        if shuffled_idx:
            perm = rng.permutation(len(Xp))               # one shuffle for the whole group
            Xp[:, shuffled_idx] = X[perm][:, shuffled_idx]
        pred = dn.predict(model, Xp, ys, "cpu") + trend
        out.append(r2_score(y, pred))
    return float(np.mean(out))

# ---- 3. Grouped permutation importance ----
r2_full = score([])
r2_no_weather = score(w_idx)                              # weather shuffled
r2_no_time = score(t_idx)                                 # time shuffled
print(f"R2 full {r2_full:.4f} | weather shuffled {r2_no_weather:.4f} | time shuffled {r2_no_time:.4f}")
print(f"Drop from shuffling weather: {r2_full - r2_no_weather:.4f}")
print(f"Drop from shuffling time:    {r2_full - r2_no_time:.4f}")

# ---- 4. Grouped Shapley split ----
v0 = score(w_idx + t_idx)                                 # everything shuffled
v_w = score(t_idx)                                        # only weather intact
v_t = score(w_idx)                                        # only time intact
v_wt = r2_full
phi_w = 0.5 * ((v_w - v0) + (v_wt - v_t))
phi_t = 0.5 * ((v_t - v0) + (v_wt - v_w))
print(f"Weather: {100*phi_w:.1f} R2 points = {100*phi_w/(phi_w+phi_t):.1f}% of explained variance")
print(f"Time:    {100*phi_t:.1f} R2 points = {100*phi_t/(phi_w+phi_t):.1f}% of explained variance")