import numpy as np, pandas as pd, matplotlib.pyplot as plt
from pathlib import Path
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

PRED = "test_predictions_train2009-2017_val2018_test2019.csv"
TREND = "trend_check_train2009-2017_val2018_test2019.csv"

df = pd.read_csv("test_predictions_train2009-2017_val2018_test2019.csv")
df["time"] = pd.to_datetime(df["time"])
df["actual"] = df["actual_GW"]
df["pred"] = df["predicted_GW"]

fig, ax = plt.subplots(figsize=(5, 4.5))
ax.scatter(df["actual_GW"], df["pred"], s=1, alpha=0.2)
lim = [df["actual_GW"].min(), df["actual_GW"].max()]; ax.plot(lim, lim, "r--")
ax.set(title="Neural Network Predicted vs Actual", xlabel="actual GW", ylabel="predicted GW")
plt.savefig("predicted_vs_actual.png")