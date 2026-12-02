"""
Per-year neural networks for GB electricity demand (ND_MW).

A separate 3-hidden-layer model is trained and tested on each year on its own
(2009, then 2010, ...). Inputs: temperature, wind, precipitation, dewpoint, HDD15.5,
hour of day (sin/cos) and an asleep/awake flag (23:00-06:59 local = asleep).

Usage:
    python demand_nn.py --data weather_and_demand_2009_19.csv
    input weather_and_demand_2009_19.csv and demand_components.csv

Within each year, rows are split 70/15/15 into train/validation/test by whole days
(--split days, default) so every season appears in each set.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

'''
python demand_nn.py --data merged_weather_demand.csv --calendar-features --hidden 56 68 40 16 --activation silu --lr 0.00316 --batch 64 --weight-decay 5.7e-6 --dropout 0.02
'''
# ---- Column mapping -------------------------------------------------------
FEATURES = [
    "temperature_2m_air", "wind_speed_10m", "precipitation_mm",
    "dewpoint_2m_temp", "HDD15.5",
]
TARGET = "residual_GW" # from the demand_components.csv file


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


def to_loader(x, y, batch, shuffle):
    ds = TensorDataset(torch.tensor(x, dtype=torch.float32),
                    torch.tensor(y, dtype=torch.float32))
    return DataLoader(ds, batch_size=batch, shuffle=shuffle)


# ---- Model ----------------------------------------------------------------
class DemandNet(nn.Module):
    def __init__(self, n_in, hidden=(32, 64, 32), dropout=0.0):
        super().__init__()

        layers = []
        previous = n_in

        for width in hidden:
            layers.extend([
                nn.Linear(previous, width),
                nn.Sigmoid(),
                nn.Dropout(dropout),
            ])
            previous = width

        layers.append(nn.Linear(previous, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)


# ---- Train / evaluate -----------------------------------------------------
def run_epoch(model, loader, loss_fn, device, opt=None):
    model.train(opt is not None)
    total, n = 0.0, 0
    with torch.set_grad_enabled(opt is not None):
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            loss = loss_fn(model(xb), yb)
            if opt:
                opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item() * len(xb); n += len(xb)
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
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if ep % 10 == 0 or ep == 1:
            print(f"epoch {ep:4d}  train {tr:.4f}  val {va:.4f}")
        if wait >= patience:
            print(f"early stop at epoch {ep}"); break
    model.load_state_dict(best_state)
    return hist


@torch.no_grad()
def predict(model, x, y_scaler, device):
    model.eval()
    out = model(torch.tensor(x, dtype=torch.float32).to(device)).cpu().numpy()
    return y_scaler.inverse(out)


def metrics(y, p):
    err = p - y
    return {
        "RMSE_GW": float(np.sqrt(np.mean(err ** 2))),
        "MAE_GW": float(np.mean(np.abs(err))),
        "MAPE_%": float(np.mean(np.abs(err / y)) * 100),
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
    ax[2].set(title="First test points", ylabel="MW"); ax[2].legend()
    ax[2].tick_params(axis="x", rotation=30)
    fig.tight_layout(); fig.savefig(outdir / f"results_{year}.png", dpi=130); plt.close(fig)


def run_year(df, feats, year, a, device, out):
    rng = np.random.default_rng(a.seed + year)
    torch.manual_seed(a.seed + year)
    d = df[df["year"] == year]
    tr, va, te = split_within_year(d, a.split, a.val_frac, a.test_frac, rng)
    print(f"\n=== {year}: train {len(tr)}, val {len(va)}, test {len(te)} ===")
    xs = Scaler().fit(tr[feats].values); ys = Scaler().fit(tr[TARGET].values)
    prep = lambda x: (xs.transform(x[feats].values), ys.transform(x[TARGET].values))
    (xtr, ytr), (xva, yva), (xte, _) = prep(tr), prep(va), prep(te)
    model = DemandNet(len(feats), a.hidden, a.dropout).to(device)
    hist = train(model, to_loader(xtr, ytr, a.batch, True), to_loader(xva, yva, a.batch, False),
                a.epochs, a.lr, a.weight_decay, a.patience, device)
    res = {}
    for name, x_, X in [("train", tr, xtr), ("val", va, xva), ("test", te, xte)]:
        res[name] = metrics(x_[TARGET].values, predict(model, X, ys, device))
    print("test", {k: round(v, 3) for k, v in res["test"].items()})
    pred_te = predict(model, xte, ys, device)
    plots(hist, te, pred_te, out, year)
    pd.DataFrame({"time": te["time"].values, "actual_MW": te[TARGET].values,
                "predicted_MW": pred_te}).sort_values("time").to_csv(out / f"test_predictions_{year}.csv", index=False)
    torch.save({"state_dict": model.state_dict(), "features": feats, "hidden": a.hidden,
                "x_mu": xs.mu, "x_sd": xs.sd, "y_mu": ys.mu, "y_sd": ys.sd}, out / f"model_{year}.pt")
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
    p.add_argument("--split", choices=["days", "chronological"], default="days")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--hidden", type=int, nargs="+", default=[64, 64, 32])
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--calendar-features", action="store_true",
                help="also add cyclic day-of-week / day-of-year inputs")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    out = Path(a.out); out.mkdir(exist_ok=True)
    df, feats = load_data(a.data, a.calendar_features)
    print(f"device={device}  features={feats}")

    results = {}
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


#3 Day lag?
# change features and metrics
# change size