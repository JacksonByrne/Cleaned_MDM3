# Demand NN hyperparameter tuning

Data: `weather_and_demand_2009_19.csv` (inputs) merged with `demand_components.csv` (target `underlying_demand_GW`).
Inputs: temperature, wind, precipitation, dewpoint, HDD15.5, hour sin/cos, asleep, plus day-of-week and day-of-year sin/cos.
Split: same whole-day 70/15/15 split as `demand_nn.py`. Tuning used validation loss on 2010, 2014 and 2018 only; the test sets were used only in the final check.

## Final check (all 11 years x 3 seeds, test set)

| Model | Test RMSE (GW) | MAPE % | R2 | Years better than current |
|---|---|---|---|---|
| Current [64,64,32] sigmoid, lr 1e-3, batch 128 | 1.629 | 3.20 | 0.950 | - |
| Grid best [50,20] ReLU | 1.574 | 3.10 | 0.954 | 9/11 |
| Optuna rank 3 [56,68,40,16] SiLU | 1.543 | 2.88 | 0.955 | 10/11 |
| Optuna best [95,100,22,11] SiLU | 1.519 | 2.87 | 0.956 | 9/11 |

## Recommended run
    python demand_nn.py --data <merged csv> --calendar-features --hidden 56 68 40 16 \
        --activation silu --lr 0.00316 --batch 64 --weight-decay 5.7e-6 --dropout 0.02

## Reproduce
    pip install torch optuna pandas matplotlib
    python tune_demand_nn.py --stage grid
    python tune_demand_nn.py --stage optuna --trials 100
    python tune_demand_nn.py --stage final
