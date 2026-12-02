"""
Improved version of the Keras grid search, plus a Bayesian (Optuna) search.
Expects x_train, y_train already defined (standardised numpy arrays).

Fixes vs the original snippet:
  * lr 0.05 -> 1e-3 (0.05 is far too high for Adam; it makes results noisy)
  * epochs 20 / patience 2 -> 300 / 20, with restore_best_weights=True
  * ReduceLROnPlateau, same as demand_nn.py
  * validation set = random whole days, not the last 20% of rows
    (if rows are in time order, the last 20% is just Oct-Dec = winter only)
  * average over several seeds so ranking is not decided by initialisation luck
  * models are not all kept in memory; only the best is refit
"""
import numpy as np
import keras

# ---------------------------------------------------------------- split
# If you have a "day" array aligned with x_train, split by whole days:
#   days = np.unique(day); rng = np.random.default_rng(0); rng.shuffle(days)
#   val_mask = np.isin(day, days[:int(0.2 * len(days))])
# Otherwise a random row split is still much better than the last 20%:
rng = np.random.default_rng(0)
val_mask = rng.random(len(x_train)) < 0.2
x_tr, x_val = x_train[~val_mask], x_train[val_mask]
y_tr, y_val = y_train[~val_mask], y_train[val_mask]


def net_architecture(units, act_func, batch_size=128, n_epochs=300, lr=1e-3,
                     weight_decay=1e-5, dropout=0.0, seed=42, verbose=False):
    keras.utils.set_random_seed(seed)
    layers = [keras.layers.Input(shape=[x_tr.shape[1]])]
    for u in units:
        layers.append(keras.layers.Dense(u, activation=act_func,
                                         kernel_regularizer=keras.regularizers.L2(weight_decay)))
        if dropout > 0:
            layers.append(keras.layers.Dropout(dropout))
    layers.append(keras.layers.Dense(1))
    net = keras.Sequential(layers)
    net.compile(loss="mse", optimizer=keras.optimizers.Adam(learning_rate=lr))
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=20, restore_best_weights=True),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=6)]
    hist = net.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=n_epochs,
                   batch_size=batch_size, callbacks=cbs, verbose=0)
    best_val = min(hist.history["val_loss"])
    if verbose:
        print(f"{act_func} {units}: best val loss = {best_val:.4f}")
    return net, hist, best_val


def score(units, act, seeds=(0, 1, 2), **kw):
    """Mean best validation loss over several seeds."""
    return float(np.mean([net_architecture(units, act, seed=s, **kw)[2] for s in seeds]))


# ---------------------------------------------------------------- 1. grid (your original)
neurons = [5, 20, 50]
layer_setups = [[a] for a in neurons] \
             + [[a, b] for a in neurons for b in neurons] \
             + [[a, b, c] for a in neurons for b in neurons for c in neurons]

results = {}
for l in layer_setups:
    for a in ["tanh", "relu", "sigmoid"]:
        results[f"{a}_{l}"] = score(l, a)
        print(f"{a}_{l:<14}  val_loss = {results[f'{a}_{l}']:.4f}")

sorted_res = sorted(results.items(), key=lambda x: x[1])
for label, val in sorted_res[:10]:
    print(f"{label:22s}  val_loss = {val:.4f}")


# ---------------------------------------------------------------- 2. Bayesian search
import optuna

def objective(trial):
    n_layers = trial.suggest_int("n_layers", 1, 4)
    units = [trial.suggest_int(f"w{i}", 8, 256, log=True) for i in range(n_layers)]
    return score(
        units,
        trial.suggest_categorical("act", ["tanh", "relu", "sigmoid", "silu", "gelu"]),
        seeds=(0,),                     # one seed during search for speed
        lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        batch_size=trial.suggest_categorical("batch", [32, 64, 128, 256]),
        weight_decay=trial.suggest_float("wd", 1e-7, 1e-3, log=True),
        dropout=trial.suggest_float("dropout", 0.0, 0.3),
    )

study = optuna.create_study(direction="minimize",
                            sampler=optuna.samplers.TPESampler(seed=0, multivariate=True))
study.optimize(objective, n_trials=60)
print("best:", study.best_value, study.best_params)
print(optuna.importance.get_param_importances(study))

# Refit the winner with 3 seeds to check it really beats the grid best
p = study.best_params
best_units = [p[f"w{i}"] for i in range(p["n_layers"])]
print("optuna best, 3 seeds:", score(best_units, p["act"], lr=p["lr"], batch_size=p["batch"],
                                     weight_decay=p["wd"], dropout=p["dropout"]))
