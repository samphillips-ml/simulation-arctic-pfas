# gnn/train_kriging_baseline.py
# Ordinary kriging baseline for PFOA bias correction residuals.
# Run from repo root: python gnn/train_kriging_baseline.py
# Requires: pip install pykrige --break-system-packages  (if not already installed)

import numpy as np
import pandas as pd
from pykrige.ok import OrdinaryKriging

# ---------------- CONFIG: match train_bias_correction.py ----------------
RESIDUALS_CSV = "validation/obs_vs_sim_residuals.csv"
RESIDUAL_COL = "residual"
LAT_COL = "lat"
LON_COL = "lon"
SEED = 42
VARIOGRAM_MODELS = ["spherical", "exponential", "gaussian"]
ROUND_DECIMALS = 4  # must match train_bias_correction.py
# --------------------------------------------------------------------------

rng = np.random.default_rng(SEED)

df = pd.read_csv(RESIDUALS_CSV)
print(f"{len(df)} rows loaded from {RESIDUALS_CSV}")

# Exclude any land-matched rows -- not physically meaningful
if "matched_cell_is_land" in df.columns:
    before = len(df)
    df = df[df["matched_cell_is_land"] == False].reset_index(drop=True)
    print(f"dropped {before - len(df)} land-matched rows, {len(df)} remain")

for c in [RESIDUAL_COL, LAT_COL, LON_COL]:
    assert c in df.columns, f"missing column: {c}"

# Station key from lat/lon -- same convention as train_bias_correction.py
df["station_key"] = (
    df[LAT_COL].round(ROUND_DECIMALS).astype(str) + "_" +
    df[LON_COL].round(ROUND_DECIMALS).astype(str)
)
print(f"{df['station_key'].nunique()} unique stations after filtering")

# ---- Same station-level split logic as the GNN script ----
stations = df["station_key"].unique()
rng.shuffle(stations)
n_tr = int(0.7 * len(stations))
n_va = int(0.15 * len(stations))
tr_s = set(stations[:n_tr])
va_s = set(stations[n_tr:n_tr + n_va])
te_s = set(stations[n_tr + n_va:])

tr = df["station_key"].isin(tr_s).values
va = df["station_key"].isin(va_s).values
te = df["station_key"].isin(te_s).values
print(f"events -- train {tr.sum()}, val {va.sum()}, test {te.sum()}")

train_df = df[tr]
val_df = df[va]
test_df = df[te]


def rmse(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


# ---- Model selection: pick variogram by val RMSE ----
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
        pred, var = ok.execute(
            "points", val_df[LON_COL].values, val_df[LAT_COL].values
        )
        v_rmse = rmse(np.asarray(pred), val_df[RESIDUAL_COL].values)
        print(f"  variogram={vmodel:12s} val RMSE={v_rmse:.4f}")
        if v_rmse < best_val_rmse:
            best_val_rmse, best_model = v_rmse, vmodel
    except Exception as e:
        print(f"  variogram={vmodel:12s} FAILED: {e}")

print(f"\nBest variogram model: {best_model} (val RMSE {best_val_rmse:.4f})")

# ---- Refit on train+val, evaluate on held-out test ----
trainval_df = pd.concat([train_df, val_df])
ok = OrdinaryKriging(
    trainval_df[LON_COL].values,
    trainval_df[LAT_COL].values,
    trainval_df[RESIDUAL_COL].values,
    variogram_model=best_model,
    verbose=False,
    enable_plotting=False,
)
pred_test, var_test = ok.execute(
    "points", test_df[LON_COL].values, test_df[LAT_COL].values
)
test_rmse = rmse(np.asarray(pred_test), test_df[RESIDUAL_COL].values)
mean_kriging_var = float(np.mean(var_test))

print(f"\nKriging test RMSE: {test_rmse:.4f}")
print(f"Mean kriging prediction variance on test: {mean_kriging_var:.4f}")
print("(high variance = kriging itself flags low confidence in that region --")
print(" compare qualitatively against your Layer 2 sparse-obs uncertainty notes)")