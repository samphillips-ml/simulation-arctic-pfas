# gnn/train_kriging_baseline_multiseed.py
# Same idea as train_bias_correction_multiseed.py: repeat kriging across
# many station-level splits (same seed convention) to get mean +/- std
# test RMSE, directly comparable to the GNN ladder's multi-seed results.
#
# Run from repo root: python gnn/train_kriging_baseline_multiseed.py
# Requires: pip install pykrige --break-system-packages  (if not already installed)

import numpy as np
import pandas as pd
from pykrige.ok import OrdinaryKriging

# ---------------- CONFIG: match train_bias_correction_multiseed.py ----------------
RESIDUALS_CSV = "validation/obs_vs_sim_residuals.csv"
RESIDUAL_COL = "residual"
LAT_COL = "lat"
LON_COL = "lon"
ROUND_DECIMALS = 4
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
N_SEEDS = 20
SEEDS = list(range(N_SEEDS))
VARIOGRAM_MODELS = ["spherical", "exponential", "gaussian"]
# ------------------------------------------------------------------------------------

df = pd.read_csv(RESIDUALS_CSV)
if "matched_cell_is_land" in df.columns:
    df = df[df["matched_cell_is_land"] == False].reset_index(drop=True)

df["station_key"] = (
    df[LAT_COL].round(ROUND_DECIMALS).astype(str) + "_" +
    df[LON_COL].round(ROUND_DECIMALS).astype(str)
)

all_stations = sorted(df["station_key"].unique())
print(f"{len(df)} rows, {len(all_stations)} unique stations, "
      f"running {N_SEEDS} splits\n")


def rmse(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def fit_and_eval(train_df, val_df, test_df):
    best_model, best_val_rmse = None, float("inf")
    for vmodel in VARIOGRAM_MODELS:
        try:
            ok = OrdinaryKriging(
                train_df[LON_COL].values,
                train_df[LAT_COL].values,
                train_df[RESIDUAL_COL].values,
                variogram_model=vmodel,
                verbose=False,
                enable_plotting=False,
            )
            pred, _ = ok.execute(
                "points", val_df[LON_COL].values, val_df[LAT_COL].values
            )
            v_rmse = rmse(np.asarray(pred), val_df[RESIDUAL_COL].values)
            if v_rmse < best_val_rmse:
                best_val_rmse, best_model = v_rmse, vmodel
        except Exception:
            continue

    if best_model is None:
        return None, None

    trainval_df = pd.concat([train_df, val_df])
    ok = OrdinaryKriging(
        trainval_df[LON_COL].values,
        trainval_df[LAT_COL].values,
        trainval_df[RESIDUAL_COL].values,
        variogram_model=best_model,
        verbose=False,
        enable_plotting=False,
    )
    pred_test, _ = ok.execute(
        "points", test_df[LON_COL].values, test_df[LAT_COL].values
    )
    test_rmse = rmse(np.asarray(pred_test), test_df[RESIDUAL_COL].values)
    return test_rmse, best_model


results = []
model_choices = []

for seed in SEEDS:
    rng = np.random.default_rng(seed)
    stations = np.array(all_stations)
    rng.shuffle(stations)
    n_tr = int(round(TRAIN_FRAC * len(stations)))
    n_va = int(round(VAL_FRAC * len(stations)))
    tr_s = set(stations[:n_tr])
    va_s = set(stations[n_tr:n_tr + n_va])
    te_s = set(stations[n_tr + n_va:])

    train_df = df[df["station_key"].isin(tr_s)]
    val_df = df[df["station_key"].isin(va_s)]
    test_df = df[df["station_key"].isin(te_s)]

    test_rmse, best_model = fit_and_eval(train_df, val_df, test_df)
    if test_rmse is None:
        print(f"seed {seed:2d} FAILED (all variogram fits errored) -- skipping")
        continue

    results.append(test_rmse)
    model_choices.append(best_model)
    print(f"seed {seed:2d} done -- test RMSE {test_rmse:.4f}  "
          f"(variogram={best_model})")

results = np.array(results)
print(f"\n--- kriging test RMSE across {len(results)} station splits ---")
print(f"mean +/- std: {results.mean():.4f} +/- {results.std():.4f}  "
      f"(min {results.min():.4f}, max {results.max():.4f})")

from collections import Counter
print(f"variogram model selected: {dict(Counter(model_choices))}")

print("\nCompare directly against train_bias_correction_multiseed.py output "
      "(mean_offset, linear, mlp, gcn) -- same seed convention, same split "
      "fractions, so these numbers are apples-to-apples.")