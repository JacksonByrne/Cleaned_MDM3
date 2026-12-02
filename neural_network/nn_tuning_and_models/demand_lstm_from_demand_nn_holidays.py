"""Two-branch LSTM for GB electricity demand residuals.

Uses the original FFNN weather/calendar features and residual_GW target.
The hourly branch sees the current and previous 8 hours; the daily branch
sees the same hour on the previous 7 days (both lengths configurable).

Example:
 python demand_lstm_from_ffnn.py --data merged_residual.csv --calendar-features \
   --lstm-hidden 16 --hidden 56 68 40 16 --activation silu \
   --train-years 2009 2010 2011 2012 2013 2014 2015 2016 2017 \
   --val-years 2018 --test-years 2019 --out lstm_output
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import holidays
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# ---- Column mapping -------------------------------------------------------
FEATURES = [ #Taken from the merged_residual.csv file
    "temperature_2m_air", "wind_speed_10m", "precipitation_mm",
    "dewpoint_2m_temp", "HDD15.5", "embedded_solar_cap_MW",
]
TARGET = "residual_GW"
DETREND_COLUMN = "residual_GW"


# ---- Data -----------------------------------------------------------------
ASLEEP_HOURS = {23, 0, 1, 2, 3, 4, 5, 6} 

def load_data(path, calendar_features=False):
    df = pd.read_csv(path)
    utc = pd.to_datetime(df["time_utc"], utc=True)
    df["time"] = utc.dt.tz_localize(None)

    local = utc.dt.tz_convert("Europe/London")

    # Keep the existing convention: each model covers a UTC calendar year.
    df["year"] = utc.dt.year

    df["hour_local"] = local.dt.hour
    df["day_local"] = local.dt.tz_localize(None).dt.normalize()

    df["asleep"] = df["hour_local"].isin(ASLEEP_HOURS).astype(float)
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_local"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_local"] / 24)

    feats = list(FEATURES) + ["hour_sin", "hour_cos", "asleep"]

    # ---- Holiday features (England & Wales bank holidays, local date) ----
    d = df["day_local"]
    yrs = range(int(d.dt.year.min()) - 1, int(d.dt.year.max()) + 2)
    bh = holidays.country_holidays("GB", subdiv="ENG", years=yrs)
    bh_dates = pd.to_datetime(list(bh.keys()))

    df["is_bank_holiday"] = d.isin(bh_dates).astype(float)
    df["is_day_before_bh"] = (d + pd.Timedelta(days=1)).isin(bh_dates).astype(float)
    df["is_day_after_bh"] = (d - pd.Timedelta(days=1)).isin(bh_dates).astype(float)

    md = d.dt.month * 100 + d.dt.day
    df["is_christmas_day"] = (md == 1225).astype(float)
    df["is_christmas_eve"] = (md == 1224).astype(float)
    df["is_boxing_day"] = (md == 1226).astype(float)
    df["is_new_years_day"] = (md == 101).astype(float)
    df["is_nye"] = (md == 1231).astype(float)
    df["is_xmas_period"] = ((md >= 1224) | (md <= 102)).astype(float)

    feats += [
        "is_bank_holiday", "is_day_before_bh", "is_day_after_bh",
        "is_christmas_day", "is_christmas_eve", "is_boxing_day",
        "is_new_years_day", "is_nye", "is_xmas_period",
    ]

    if calendar_features:
        for name, val, period in [
            ("dow", local.dt.dayofweek, 7),
            ("doy", local.dt.dayofyear, 365.25),
        ]:
            df[f"{name}_sin"] = np.sin(2 * np.pi * val / period)
            df[f"{name}_cos"] = np.cos(2 * np.pi * val / period)
            feats += [f"{name}_sin", f"{name}_cos"]

    df = (
        df.dropna(subset=feats + [TARGET])
        .sort_values("time")
        .reset_index(drop=True)
    )

    return df, feats


def split_within_year(d, mode, val_frac, test_frac, rng):
    """Split one year's rows into train/val/test.
    'days'         : whole days assigned at random (all seasons in every set, no hour leakage)
    'chronological': first part train, then val, then test (test = end of year)
    """
    if mode == "chronological":
        n = len(d); i, j = int(n * (1 - val_frac - test_frac)), int(n * (1 - test_frac))
        return d.iloc[:i], d.iloc[i:j], d.iloc[j:]
    day = d["day_local"]
    days = day.unique(); rng.shuffle(days)
    n = len(days); nt, nv = int(n * test_frac), int(n * val_frac)
    test_d, val_d = set(days[:nt]), set(days[nt:nt + nv])
    return d[~day.isin(test_d | val_d)], d[day.isin(val_d)], d[day.isin(test_d)]


class Scaler:
    """Standardise with train-set statistics only."""
    def fit(self, x):
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-8
        return self
    def transform(self, x): return (x - self.mu) / self.sd
    def inverse(self, z): return z * self.sd + self.mu


def make_sequences(df, feats, xs, ys, target, hourly_steps=9, daily_steps=7):
    """Construct sequences from the full chronological dataset before selecting split targets.

    Each prediction uses the current hour and past hours only. Previous-day
    inputs are sampled at 24-hour intervals. Missing timestamps are skipped.
    """
    ordered = df.sort_values("time").reset_index(drop=True)
    X = xs.transform(ordered[feats].to_numpy()).astype(np.float32)
    y = ys.transform(target(ordered)).astype(np.float32)
    times = pd.DatetimeIndex(ordered["time"])

    offsets_h = np.arange(hourly_steps - 1, -1, -1)
    offsets_d = 24 * np.arange(daily_steps, 0, -1)
    # Vectorised timestamp lookup avoids slow per-row pandas operations.
    hourly_idx = np.column_stack([
        times.get_indexer(times - pd.Timedelta(hours=int(h))) for h in offsets_h
    ])
    daily_idx = np.column_stack([
        times.get_indexer(times - pd.Timedelta(hours=int(h))) for h in offsets_d
    ])
    valid = (hourly_idx >= 0).all(axis=1) & (daily_idx >= 0).all(axis=1)
    return X[hourly_idx[valid]], X[daily_idx[valid]], y[valid], ordered.loc[valid].copy()


def to_loader(x_hourly, x_daily, y, batch, shuffle):
    ds = TensorDataset(
        torch.as_tensor(x_hourly, dtype=torch.float32),
        torch.as_tensor(x_daily, dtype=torch.float32),
        torch.as_tensor(y, dtype=torch.float32),
    )
    return DataLoader(ds, batch_size=batch, shuffle=shuffle)


# ---- Model ----------------------------------------------------------------
ACTIVATIONS = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "relu": nn.ReLU,
               "silu": nn.SiLU, "gelu": nn.GELU}


class DemandLSTM(nn.Module):
    def __init__(self, n_features, lstm_hidden=16, hidden=(56, 68, 40, 16),
                 dropout=0.02, activation="silu"):
        super().__init__()
        self.hourly_lstm = nn.LSTM(n_features, lstm_hidden, batch_first=True)
        self.daily_lstm = nn.LSTM(n_features, lstm_hidden, batch_first=True)

        # A skip connection passes current-hour weather/calendar inputs directly
        # to the dense head, alongside both learned temporal representations.
        layers = []
        previous = 2 * lstm_hidden + n_features
        for width in hidden:
            layers.extend([nn.Linear(previous, width),
                           ACTIVATIONS[activation](), nn.Dropout(dropout)])
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.head = nn.Sequential(*layers)

    def forward(self, x_hourly, x_daily):
        _, (h_hourly, _) = self.hourly_lstm(x_hourly)
        _, (h_daily, _) = self.daily_lstm(x_daily)
        current = x_hourly[:, -1, :]
        combined = torch.cat((h_hourly[-1], h_daily[-1], current), dim=1)
        return self.head(combined).squeeze(-1)


# ---- Train / evaluate -----------------------------------------------------
def run_epoch(model, loader, loss_fn, device, opt=None):
    model.train(opt is not None)
    total, n = 0.0, 0
    with torch.set_grad_enabled(opt is not None):
        for xh, xd, yb in loader:
            xh, xd, yb = xh.to(device), xd.to(device), yb.to(device)
            loss = loss_fn(model(xh, xd), yb)
            if opt:
                opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(yb); n += len(yb)
    return total / n


def train(model, train_dl, val_dl, epochs, lr, weight_decay, patience, device):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(patience // 3, 1))
    loss_fn = nn.MSELoss()
    best, best_state, wait, hist = float("inf"), None, 0, {"train": [], "val": []}
    for ep in range(1, epochs + 1):
        tr = run_epoch(model, train_dl, loss_fn, device, opt)
        va = run_epoch(model, val_dl, loss_fn, device)
        sched.step(va)
        hist["train"].append(tr); hist["val"].append(va)
        if va < best - 1e-6:
            best, wait = va, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if ep % 10 == 0 or ep == 1:
            print(f"epoch {ep:4d}  train {tr:.4f}  val {va:.4f}")
        if wait >= patience:
            print(f"early stop at epoch {ep}"); break
    model.load_state_dict(best_state)
    return hist


@torch.no_grad()
def predict(model, x_hourly, x_daily, y_scaler, device, batch=2048):
    model.eval()
    parts = []
    for i in range(0, len(x_hourly), batch):
        xh = torch.as_tensor(x_hourly[i:i+batch], dtype=torch.float32, device=device)
        xd = torch.as_tensor(x_daily[i:i+batch], dtype=torch.float32, device=device)
        parts.append(model(xh, xd).cpu().numpy())
    return y_scaler.inverse(np.concatenate(parts))


def metrics(y, p):
    err = p - y
    return {
        "RMSE_GW": float(np.sqrt(np.mean(err ** 2))),
        "MAE_GW": float(np.mean(np.abs(err))),
        "MAPE_%": float(np.mean(np.abs(err[np.abs(y) > 1e-6] / y[np.abs(y) > 1e-6])) * 100) if np.any(np.abs(y) > 1e-6) else float("nan"),
        "R2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
    }


def plots(hist, test_df, pred, outdir, year):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(hist["train"], label="train"); ax[0].plot(hist["val"], label="validation")
    ax[0].set(title=f"{year} loss (standardised MSE)", xlabel="epoch", yscale="log"); ax[0].legend()
    t = test_df.sort_values("time"); idx = t.index.get_indexer(test_df.index)
    y = test_df[TARGET].values
    ax[1].scatter(y, pred, s=3, alpha=0.4)
    lim = [y.min(), y.max()]; ax[1].plot(lim, lim, "r--")
    ax[1].set(title=f"{year} predicted vs actual (test)", xlabel="actual GW", ylabel="predicted GW")
    o = np.argsort(test_df["time"].values)[:24 * 7]
    ax[2].plot(test_df["time"].values[o], y[o], ".-", label="actual")
    ax[2].plot(test_df["time"].values[o], pred[o], ".-", label="predicted")
    ax[2].set(title="First test points", ylabel="GW"); ax[2].legend()
    ax[2].tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(outdir / f"results_{year}.png", dpi=130); plt.close(fig)


def check_trend(df, slope, intercept, tr, out, label):
    """Verify detrending: annual means of the detrended target should be ~flat."""
    annual = df.groupby("year")[DETREND_COLUMN].mean()
    t = pd.DataFrame({"raw_mean_GW": annual,
                      "trend_GW": slope * annual.index + intercept})
    t["detrended_mean_GW"] = t["raw_mean_GW"] - t["trend_GW"]
    t["in_train"] = t.index.isin(tr["year"].unique())
    tt = t[t["in_train"]]
    s_raw = np.polyfit(tt.index, tt["raw_mean_GW"], 1)[0]
    s_det = np.polyfit(tt.index, tt["detrended_mean_GW"], 1)[0]
    print(t.round(3).to_string())
    print(f"slope of annual means on train years: raw {s_raw:+.4f} GW/yr -> detrended {s_det:+.4f} GW/yr")
    t.to_csv(out / f"trend_check_{label}.csv")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(t.index, t["raw_mean_GW"], "o-", label="raw annual mean")
    ax.plot(t.index, t["trend_GW"], "--", label="fitted trend (train years)")
    ax.plot(t.index, t["detrended_mean_GW"] + intercept + slope * tt.index.to_numpy().mean(), "s-",
            label="detrended annual mean (shifted to same level)")
    ax.set(xlabel="year", ylabel="GW", title="Annual mean demand before and after detrending")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(out / f"trend_check_{label}.png", dpi=130); plt.close(fig)


def run_year(df, feats, year, a, device, out, splits=None):
    """splits=(train_df, val_df, test_df) overrides the within-year split."""
    seed = a.seed + (year if isinstance(year, int) else 0)
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    if splits is not None:
        tr, va, te = splits
    else:
        d = df[df["year"] == year]
        tr, va, te = split_within_year(d, a.split, a.val_frac, a.test_frac, rng)
    print(f"\n=== {year}: train {len(tr)}, val {len(va)}, test {len(te)} ===")

    # ---- optional detrending: fit a line to annual mean demand on TRAIN years only
    slope, intercept = 0.0, 0.0
    if a.detrend and tr["year"].nunique() >= 2:
        assert TARGET == DETREND_COLUMN, f"detrend only supports {DETREND_COLUMN}, TARGET is {TARGET}"
        annual = tr.groupby("year")[DETREND_COLUMN].mean()
        print(f"detrending column: {DETREND_COLUMN}")
        slope, intercept = np.polyfit(annual.index.values, annual.values, 1)
        print(f"trend: {slope:+.3f} GW per year (fitted on train years {list(annual.index)})")
        check_trend(df, slope, intercept, tr, out, year)
    trend = lambda x: slope * x["year"].values + intercept      # 0 if no detrend
    target = lambda x: x[TARGET].values - trend(x)               # what the net learns

    xs = Scaler().fit(tr[feats].values)
    ys = Scaler().fit(target(tr))

    xh, xd, y, valid_df = make_sequences(
        df, feats, xs, ys, target, a.hourly_steps, a.daily_steps
    )
    train_mask = valid_df["time"].isin(tr["time"]).to_numpy()
    val_mask = valid_df["time"].isin(va["time"]).to_numpy()
    test_mask = valid_df["time"].isin(te["time"]).to_numpy()

    xtr_h, xtr_d, ytr = xh[train_mask], xd[train_mask], y[train_mask]
    xva_h, xva_d, yva = xh[val_mask], xd[val_mask], y[val_mask]
    xte_h, xte_d = xh[test_mask], xd[test_mask]
    tr, va, te = (valid_df.loc[mask].copy() for mask in
                  (train_mask, val_mask, test_mask))
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError("A split has no valid sequences. Check timestamps and split sizes.")
    print(f"Valid sequences: train={len(tr)}, val={len(va)}, test={len(te)}")

    model = DemandLSTM(len(feats), lstm_hidden=a.lstm_hidden,
                       hidden=a.hidden, dropout=a.dropout,
                       activation=a.activation).to(device)
    hist = train(model,
                 to_loader(xtr_h, xtr_d, ytr, a.batch, True),
                 to_loader(xva_h, xva_d, yva, a.batch, False),
                 a.epochs, a.lr, a.weight_decay, a.patience, device)
    res = {}
    for name, subset, seq_h, seq_d in [
        ("train", tr, xtr_h, xtr_d),
        ("val", va, xva_h, xva_d),
        ("test", te, xte_h, xte_d),
    ]:
        prediction = predict(model, seq_h, seq_d, ys, device) + trend(subset)
        res[name] = metrics(subset[TARGET].values, prediction)
    print("test", {k: round(v, 3) for k, v in res["test"].items()})
    pred_te = predict(model, xte_h, xte_d, ys, device) + trend(te)
    plots(hist, te, pred_te, out, year)
    pd.DataFrame({"time": te["time"].values,
                  "actual_GW": te[TARGET].values,
                  "predicted_GW": pred_te}).sort_values("time").to_csv(
                      out / f"test_predictions_{year}.csv", index=False)
    torch.save({"state_dict": model.state_dict(), "features": feats,
                "hidden": a.hidden, "lstm_hidden": a.lstm_hidden,
                "hourly_steps": a.hourly_steps, "daily_steps": a.daily_steps,
                "activation": a.activation, "dropout": a.dropout,
                "x_mu": xs.mu, "x_sd": xs.sd,
                "y_mu": ys.mu, "y_sd": ys.sd,
                "target": TARGET, "trend_slope": slope,
                "trend_intercept": intercept}, out / f"model_{year}.pt")
    return res

def save_metrics_png(table, path, title):
    """Save a DataFrame of metrics as a readable PNG table."""
    display = table.copy()

    cell_text = [
        [
            f"{value:.4f}" if pd.notna(value) else "—"
            for value in row
        ]
        for row in display.to_numpy()
    ]

    fig, ax = plt.subplots(
        figsize=(
            max(8, 1.8 * len(display.columns)),
            max(2.5, 0.45 * len(display) + 1.5),
        )
    )
    ax.axis("off")
    ax.set_title(title, fontsize=15, pad=20)

    tbl = ax.table(
        cellText=cell_text,
        rowLabels=[str(index) for index in display.index],
        colLabels=list(display.columns),
        cellLoc="center",
        rowLoc="center",
        loc="center",
    )

    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10)
    tbl.scale(1, 1.5)

    for (row, col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_facecolor("#234567")
            cell.set_text_props(color="white", weight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#edf2f7")

    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="demand_components.csv")
    p.add_argument("--out", default="nn_output")
    p.add_argument("--years", type=int, nargs="*", default=None, help="default: every year in the file")
    p.add_argument("--train-years", type=int, nargs="+", default=None,
                help="train ONE model on these years (use with --val-years/--test-years)")
    p.add_argument("--val-years", type=int, nargs="+", default=None)
    p.add_argument("--test-years", type=int, nargs="+", default=None)
    p.add_argument("--detrend", action="store_true",
                help="remove a linear trend in annual mean demand (fitted on train years)")
    p.add_argument("--split", choices=["days", "chronological"], default="days")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--hidden", type=int, nargs="+", default=[56, 68, 40, 16], help="dense head hidden widths")
    p.add_argument("--lstm-hidden", type=int, default=16)
    p.add_argument("--hourly-steps", type=int, default=9)
    p.add_argument("--daily-steps", type=int, default=7)
    p.add_argument("--activation", choices=list(ACTIVATIONS), default="silu")
    p.add_argument("--dropout", type=float, default=0.02)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--calendar-features", action="store_true",
                help="also add cyclic day-of-week / day-of-year inputs")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.hourly_steps < 1 or a.daily_steps < 1 or a.lstm_hidden < 1:
        p.error("sequence lengths and LSTM hidden size must be positive")

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    df, feats = load_data(a.data, a.calendar_features)
    print(f"device={device}  features={feats}")
    print((df.groupby("year")[["is_bank_holiday", "is_christmas_day", "is_new_years_day"]].sum() / 24).round(1))

    results = {}
    if a.train_years:
        # One model: train on some years, validate on others, test on others
        pick = lambda ys: df[df["year"].isin(ys)]
        tr, va, te = pick(a.train_years), pick(a.val_years), pick(a.test_years)
        label = (f"train{min(a.train_years)}-{max(a.train_years)}"
            f"_val{'-'.join(map(str, a.val_years))}_test{'-'.join(map(str, a.test_years))}")
        results[label] = run_year(df, feats, label, a, device, out, splits=(tr, va, te))
    else:
        for year in (a.years or sorted(df["year"].unique())):
            results[int(year)] = run_year(df, feats, int(year), a, device, out)

    summary = pd.DataFrame({
        year: result["test"]
        for year, result in results.items()
    }).T.sort_index()

    summary.index.name = "year"

    print("\nTest metrics by year:\n", summary.round(3))

    save_metrics_png(
        summary,
        out / "overall_metrics.png",
        "Test metrics for every yearly model",
    )

    json.dump(
        {
            "args": vars(a),
            "features": feats,
            "metrics": results,
        },
        open(out / "metrics.json", "w"),
        indent=2,
    )

    print(f"saved to {out}/")


if __name__ == "__main__":
    main()

