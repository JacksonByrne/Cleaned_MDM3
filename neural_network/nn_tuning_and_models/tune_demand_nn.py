"""
Hyperparameter / architecture optimisation for demand_nn.py.

Three stages:
  1. grid   - your original idea: every 1/2/3-layer net from widths {5,20,50}
            x activations {tanh, relu, sigmoid}  (39 x 3 = 117 configs)
  2. optuna - Bayesian optimisation (TPE sampler + median pruner) over depth,
            width per layer, activation, learning rate, batch size,
            weight decay, dropout and whether to use calendar features
  3. final  - retrain the baseline and the best configs on EVERY year and
            compare test-set metrics (test set never used for selection)

Objective = mean standardised validation MSE over a few tuning years, using the
same whole-day 70/15/15 split as demand_nn.py.

Usage:
    python tune_demand_nn.py --stage grid
    python tune_demand_nn.py --stage optuna --trials 120
    python tune_demand_nn.py --stage final
"""
import argparse, json, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

import neural_network.nn_tuning.demand_nn as dn   # re-use split_within_year, Scaler, metrics

WEATHER = ["temperature_2m_air", "wind_speed_10m", "precipitation_mm",
           "dewpoint_2m_temp", "HDD15.5"]
TARGET = dn.TARGET
ACTS = {"tanh": nn.Tanh, "relu": nn.ReLU, "sigmoid": nn.Sigmoid,
        "silu": nn.SiLU, "gelu": nn.GELU}
OUT = Path("tuning_output"); OUT.mkdir(exist_ok=True)
torch.set_num_threads(1)


# ---------------------------------------------------------------- data
def load(weather_csv, comp_csv):
    """Merge weather (inputs) with demand_components (target), add time features."""
    w = pd.read_csv(weather_csv)
    c = pd.read_csv(comp_csv)
    w["time_utc"] = pd.to_datetime(w["hour_utc"], utc=True)
    c["time_utc"] = pd.to_datetime(c["time_utc"], utc=True)
    df = w[["time_utc"] + WEATHER].merge(c[["time_utc", TARGET]], on="time_utc")
    local = df["time_utc"].dt.tz_convert("Europe/London")
    df["time"] = df["time_utc"].dt.tz_localize(None)
    df["year"] = df["time_utc"].dt.year
    df["day_local"] = local.dt.tz_localize(None).dt.normalize()
    h = local.dt.hour
    df["asleep"] = h.isin(dn.ASLEEP_HOURS).astype(float)
    df["hour_sin"], df["hour_cos"] = np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24)
    for name, v, p in [("dow", local.dt.dayofweek, 7), ("doy", local.dt.dayofyear, 365.25)]:
        df[f"{name}_sin"], df[f"{name}_cos"] = np.sin(2*np.pi*v/p), np.cos(2*np.pi*v/p)
    base = WEATHER + ["hour_sin", "hour_cos", "asleep"]
    cal = base + ["dow_sin", "dow_cos", "doy_sin", "doy_cos"]
    return df.dropna().sort_values("time").reset_index(drop=True), base, cal


def make_split(df, feats, year, seed=0):
    """Identical split logic/seeding to demand_nn.run_year."""
    rng = np.random.default_rng(seed + year)
    tr, va, te = dn.split_within_year(df[df.year == year], "days", 0.15, 0.15, rng)
    xs, ys = dn.Scaler().fit(tr[feats].values), dn.Scaler().fit(tr[TARGET].values)
    t = lambda d: (torch.tensor(xs.transform(d[feats].values), dtype=torch.float32),
                   torch.tensor(ys.transform(d[TARGET].values), dtype=torch.float32))
    return dict(tr=t(tr), va=t(va), te=t(te), ys=ys,
                y_raw={"tr": tr[TARGET].values, "va": va[TARGET].values, "te": te[TARGET].values})


# ---------------------------------------------------------------- model
class Net(nn.Module):
    def __init__(self, n_in, hidden, act="sigmoid", dropout=0.0):
        super().__init__()
        layers, prev = [], n_in
        for wdt in hidden:
            layers += [nn.Linear(prev, wdt), ACTS[act]()]
            if dropout > 0: layers.append(nn.Dropout(dropout))
            prev = wdt
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
    def forward(self, x): return self.net(x).squeeze(-1)


def fit(split, cfg, seed=0, max_epochs=300, patience=30, report=None):
    """Same training recipe as demand_nn.train (Adam + ReduceLROnPlateau + early
    stopping + restore best), but with in-memory batching for speed."""
    torch.manual_seed(seed)
    xtr, ytr = split["tr"]; xva, yva = split["va"]
    model = Net(xtr.shape[1], cfg["hidden"], cfg["act"], cfg["dropout"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(patience//3, 1))
    lossf, bs, n = nn.MSELoss(), cfg["batch"], len(xtr)
    best, best_state, wait, ep = float("inf"), None, 0, 0
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, bs):
            idx = perm[i:i+bs]
            opt.zero_grad(); lossf(model(xtr[idx]), ytr[idx]).backward(); opt.step()
        model.eval()
        with torch.no_grad(): va = lossf(model(xva), yva).item()
        sched.step(va)
        if va < best - 1e-6:
            best, wait = va, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if report: report(ep, best)
        if wait >= patience: break
    model.load_state_dict(best_state)
    return model, best, ep


def evaluate(model, split):
    model.eval(); out = {}
    with torch.no_grad():
        for k in ["tr", "va", "te"]:
            p = split["ys"].inverse(model(split[k][0]).numpy())
            out[k] = dn.metrics(split["y_raw"][k], p)
    return out


# ---------------------------------------------------------------- stage 1: grid
def stage_grid(df, base, cal, years):
    neurons = [5, 20, 50]
    setups = [[a] for a in neurons] + [[a, b] for a in neurons for b in neurons] \
           + [[a, b, c] for a in neurons for b in neurons for c in neurons]
    splits = {y: make_split(df, cal, y) for y in years}
    rows, t0 = [], time.time()
    for h in setups:
        for act in ["tanh", "relu", "sigmoid"]:
            cfg = dict(hidden=h, act=act, lr=1e-3, batch=128, wd=1e-5, dropout=0.0)
            vals = [fit(splits[y], cfg, max_epochs=150, patience=15)[1] for y in years]
            rows.append(dict(label=f"{act}_{h}", act=act, hidden=str(h), depth=len(h),
                             params=sum(p.numel() for p in Net(len(cal), h, act).parameters()),
                             val_mse=float(np.mean(vals)), val_sd=float(np.std(vals))))
            print(f"{rows[-1]['label']:22s} val={rows[-1]['val_mse']:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    res = pd.DataFrame(rows).sort_values("val_mse")
    res.to_csv(OUT / "grid_results.csv", index=False)
    print(res.head(15).to_string(index=False))


# ---------------------------------------------------------------- stage 2: optuna
def stage_optuna(df, base, cal, years, n_trials):
    import optuna
    splits = {(y, c): make_split(df, cal if c else base, y) for y in years for c in (0, 1)}

    def objective(trial):
        n_layers = trial.suggest_int("n_layers", 1, 4)
        cfg = dict(
            hidden=[trial.suggest_int(f"w{i}", 8, 256, log=True) for i in range(n_layers)],
            act=trial.suggest_categorical("act", list(ACTS)),
            lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
            batch=trial.suggest_categorical("batch", [32, 64, 128, 256, 512]),
            wd=trial.suggest_float("wd", 1e-7, 1e-2, log=True),
            dropout=trial.suggest_float("dropout", 0.0, 0.3),
        )
        calf = trial.suggest_categorical("calendar", [True, False])
        vals = []
        for k, y in enumerate(years):          # prune after each year
            _, v, _ = fit(splits[(y, int(calf))], cfg, max_epochs=200, patience=20)
            vals.append(v)
            trial.report(float(np.mean(vals)), k)
            if trial.should_prune(): raise optuna.TrialPruned()
        return float(np.mean(vals))

    study = optuna.create_study(
        direction="minimize", study_name="demand_nn",
        storage=f"sqlite:///{OUT}/optuna.db", load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=0, n_startup_trials=20, multivariate=True),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=0))
    study.enqueue_trial(dict(n_layers=3, w0=64, w1=64, w2=32, act="sigmoid", lr=1e-3,
                             batch=128, wd=1e-5, dropout=0.0, calendar=True))  # your current setup
    study.optimize(objective, n_trials=n_trials, n_jobs=2)
    df_t = study.trials_dataframe().sort_values("value")
    df_t.to_csv(OUT / "optuna_trials.csv", index=False)
    print("best value", study.best_value, "\nbest params", study.best_params)
    try:
        imp = optuna.importance.get_param_importances(study)
        json.dump(imp, open(OUT / "param_importance.json", "w"), indent=2); print(imp)
    except Exception as e: print("importance failed:", e)


# ---------------------------------------------------------------- stage 3: final
def params_to_cfg(p):
    return dict(hidden=[p[f"w{i}"] for i in range(p["n_layers"])], act=p["act"], lr=p["lr"],
                batch=p["batch"], wd=p["wd"], dropout=p["dropout"]), p["calendar"]


_DF, _FEATS = None, None
def _final_job(job):
    name, cfg, calf, y, s = job
    sp = make_split(_DF, _FEATS[1] if calf else _FEATS[0], y)
    m, v, ep = fit(sp, cfg, seed=s)
    print(name, y, s, "done", flush=True)
    return dict(model=name, year=y, seed=s, epochs=ep, val_mse=v, **evaluate(m, sp)["te"])


def stage_final(df, base, cal, seeds=(0, 1, 2)):
    import optuna
    study = optuna.load_study(study_name="demand_nn", storage=f"sqlite:///{OUT}/optuna.db")
    done = sorted([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE], key=lambda t: t.value)
    grid = pd.read_csv(OUT / "grid_results.csv").iloc[0]
    cands = {
        "baseline_64-64-32_sigmoid": (dict(hidden=[64, 64, 32], act="sigmoid", lr=1e-3, batch=128,
                                           wd=1e-5, dropout=0.0), True),
        f"grid_best_{grid.label}": (dict(hidden=json.loads(grid.hidden), act=grid.act, lr=1e-3,
                                         batch=128, wd=1e-5, dropout=0.0), True),
    }
    for r, t in enumerate(done[:3]):
        cands[f"optuna_rank{r+1}"] = params_to_cfg(t.params)
    import multiprocessing as mp
    jobs = [(name, cfg, calf, int(y), s) for name, (cfg, calf) in cands.items()
            for y in sorted(df.year.unique()) for s in seeds]
    global _DF, _FEATS; _DF, _FEATS = df, (base, cal)
    with mp.get_context("fork").Pool(2) as pool:
        rows = pool.map(_final_job, jobs)
    res = pd.DataFrame(rows); res.to_csv(OUT / "final_by_year.csv", index=False)
    summ = res.groupby("model")[["val_mse", "RMSE_GW", "MAE_GW", "MAPE_%", "R2"]].agg(["mean", "std"])
    summ.to_csv(OUT / "final_summary.csv"); print(summ.round(4).to_string())
    json.dump({k: {"cfg": v[0], "calendar": v[1]} for k, v in cands.items()},
              open(OUT / "final_configs.json", "w"), indent=2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["grid", "optuna", "final"], required=True)
    ap.add_argument("--weather", default="weather_and_demand_2009_19.csv")
    ap.add_argument("--components", default="demand_components.csv")
    ap.add_argument("--tune-years", type=int, nargs="+", default=[2010, 2014, 2018])
    ap.add_argument("--trials", type=int, default=120)
    a = ap.parse_args()
    df, base, cal = load(a.weather, a.components)
    if a.stage == "grid": stage_grid(df, base, cal, a.tune_years)
    elif a.stage == "optuna": stage_optuna(df, base, cal, a.tune_years, a.trials)
    else: stage_final(df, base, cal)

