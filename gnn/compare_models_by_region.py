# gnn/compare_models_by_region.py
# Compares kriging, MLP, and GCN test error specifically broken out by
# circulation region (NAC, TAD, CAI, SBJ, POLE, BG), using the exhaustive
# hand-labeling of all 123 stations. Purpose: check whether the GCN
# (current, naive TOPAZ4-connectivity-derived graph) shows any advantage
# specifically in the SBJ region, where kriging's errors are most severe
# and most volatile -- not whether it helps in aggregate, which was
# already tested and found null.
#
# MLP is included as a control: if MLP alone (no graph) matches GCN's
# performance in SBJ, the graph isn't adding anything there either --
# the features alone would be doing the work.
#
# Run from repo root: python gnn/compare_models_by_region.py

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pykrige.ok import OrdinaryKriging

RESIDUALS_CSV = "validation/obs_vs_sim_residuals.csv"
CONN_6MO = "validation/transport_connectivity_6mo.npz"
CONN_12MO = "validation/transport_connectivity_12mo.npz"
RESIDUAL_COL = "residual"
LAT_COL = "lat"
LON_COL = "lon"
FEATURES = ["river_dist_km", "years_since_spinup",
            "sin_month", "cos_month", "grad_magnitude"]
ROUND_DECIMALS = 4
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
N_SEEDS = 20
SEEDS = list(range(N_SEEDS))
HIDDEN = 16
EPOCHS = 500
LR = 1e-2
WEIGHT_DECAY = 1e-3
VARIOGRAM_MODELS = ["spherical", "exponential", "gaussian"]

# Complete, exhaustive six-group labeling (same as summarize_error_by_region.py)
NAC_IDS = [0,1,3,5,6,7,9,12,16,25,38,44,53,69,73,76,78,79,83,88,89,93,94,95,96,97,98]
TAD_IDS = [17,35,39,43,48,54,57,70,71,75,82,85,86,87,90,91,92,99,101,102,103,104,105,106,
           107,108,109,110,111,112,113,114,115,116,117,121]
CAI_IDS = [2,4,13,15,23,40,46,58,62,63,64,66,72,80,81]
SBJ_IDS = [8,10,11,14,18,19,20,21,22,24,26,27,28,29,30,31,32,33,34,36,37,41,42,45,49,50]
POLE_IDS = [119,120,122]
BG_IDS = [47,51,52,55,56,59,60,61,65,67,68,74,77,84,100,118]

REGION_MAP = {}
for i in NAC_IDS: REGION_MAP[i] = "NAC"
for i in TAD_IDS: REGION_MAP[i] = "TAD"
for i in CAI_IDS: REGION_MAP[i] = "CAI"
for i in SBJ_IDS: REGION_MAP[i] = "SBJ"
for i in POLE_IDS: REGION_MAP[i] = "POLE"
for i in BG_IDS: REGION_MAP[i] = "BG"

# ---- Load data ----
d6 = np.load(CONN_6MO)
d12 = np.load(CONN_12MO)
conn6, conn12 = d6["conn"], d12["conn"]
ref_lat, ref_lon = d6["lat"], d6["lon"]

def station_key(la, lo):
    return f"{round(la, ROUND_DECIMALS)}_{round(lo, ROUND_DECIMALS)}"

station_order = [station_key(la, lo) for la, lo in zip(ref_lat, ref_lon)]
sta_idx = {s: i for i, s in enumerate(station_order)}

df = pd.read_csv(RESIDUALS_CSV)
if "matched_cell_is_land" in df.columns:
    df = df[df["matched_cell_is_land"] == False].reset_index(drop=True)

df["station_key"] = (
    df[LAT_COL].round(ROUND_DECIMALS).astype(str) + "_" +
    df[LON_COL].round(ROUND_DECIMALS).astype(str)
)
df["station_id"] = df["station_key"].map(sta_idx)
df = df[df["station_id"].notna()].reset_index(drop=True)
df["station_id"] = df["station_id"].astype(int)
df["region"] = df["station_id"].map(REGION_MAP)

n = len(df)
ev_sta = df["station_id"].values

C = np.maximum(conn6, conn12)
C = np.maximum(C, C.T)
A_full = C[np.ix_(ev_sta, ev_sta)].astype(np.float64)
np.fill_diagonal(A_full, 0.0)
A_hat = A_full + np.eye(n)
deg = A_hat.sum(1)
D_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
A_norm = torch.tensor(D_inv_sqrt @ A_hat @ D_inv_sqrt, dtype=torch.float32)

X_raw = df[FEATURES].values.astype(np.float64)
y_raw = df[RESIDUAL_COL].values.astype(np.float64)
all_stations = sorted(df["station_key"].unique())


class GCN(nn.Module):
    def __init__(self, adj, n_features):
        super().__init__()
        self.adj = adj
        self.l1 = nn.Linear(n_features, HIDDEN)
        self.l2 = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        h = torch.relu(self.adj @ self.l1(x))
        return (self.adj @ self.l2(h)).squeeze(-1)


def train_one(model, X, y, tr_m, va_m):
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best_va, best_state = float("inf"), None
    for ep in range(EPOCHS):
        model.train()
        opt.zero_grad()
        pred = model(X)
        loss = ((pred[tr_m] - y[tr_m]) ** 2).mean()
        loss.backward()
        opt.step()
        model.eval()
        with torch.no_grad():
            pred = model(X)
            v = torch.sqrt(((pred[va_m] - y[va_m]) ** 2).mean()).item()
            if v < best_va:
                best_va = v
                best_state = {k: p.clone() for k, p in model.state_dict().items()}
    model.load_state_dict(best_state)
    return model


def kriging_fit(train_df, val_df):
    best_model, best_val_rmse = None, float("inf")
    for vmodel in VARIOGRAM_MODELS:
        try:
            ok = OrdinaryKriging(
                train_df[LON_COL].values, train_df[LAT_COL].values,
                train_df[RESIDUAL_COL].values,
                variogram_model=vmodel, verbose=False, enable_plotting=False,
            )
            pred, _ = ok.execute("points", val_df[LON_COL].values, val_df[LAT_COL].values)
            v_rmse = np.sqrt(np.mean((np.asarray(pred) - val_df[RESIDUAL_COL].values) ** 2))
            if v_rmse < best_val_rmse:
                best_val_rmse, best_model = v_rmse, vmodel
        except Exception:
            continue
    if best_model is None:
        return None
    trainval_df = pd.concat([train_df, val_df])
    return OrdinaryKriging(
        trainval_df[LON_COL].values, trainval_df[LAT_COL].values,
        trainval_df[RESIDUAL_COL].values,
        variogram_model=best_model, verbose=False, enable_plotting=False,
    )


records = []

for seed in SEEDS:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    stations = np.array(all_stations)
    rng.shuffle(stations)
    n_tr = int(round(TRAIN_FRAC * len(stations)))
    n_va = int(round(VAL_FRAC * len(stations)))
    tr_s = set(stations[:n_tr])
    va_s = set(stations[n_tr:n_tr + n_va])
    te_s = set(stations[n_tr + n_va:])

    tr = df["station_key"].isin(tr_s).values
    va = df["station_key"].isin(va_s).values
    te = df["station_key"].isin(te_s).values

    mu, sd = X_raw[tr].mean(0), X_raw[tr].std(0) + 1e-9
    X = torch.tensor((X_raw - mu) / sd, dtype=torch.float32)
    y = torch.tensor(y_raw, dtype=torch.float32)
    tr_m, va_m = torch.tensor(tr), torch.tensor(va)

    mlp = train_one(GCN(torch.eye(n), len(FEATURES)), X, y, tr_m, va_m)
    gcn = train_one(GCN(A_norm, len(FEATURES)), X, y, tr_m, va_m)
    mlp.eval(); gcn.eval()
    with torch.no_grad():
        mlp_pred = mlp(X).numpy()
        gcn_pred = gcn(X).numpy()

    train_df, val_df, test_df = df[tr], df[va], df[te]
    krig = kriging_fit(train_df, val_df)
    if krig is None:
        continue
    trainval_df = pd.concat([train_df, val_df])
    krig_pred_arr, _ = krig.execute(
        "points", test_df[LON_COL].values, test_df[LAT_COL].values
    )
    krig_pred_arr = np.asarray(krig_pred_arr)

    test_idx = np.where(te)[0]
    for k, idx in enumerate(test_idx):
        true_val = y_raw[idx]
        records.append({
            "seed": seed,
            "station_id": df.iloc[idx]["station_id"],
            "region": df.iloc[idx]["region"],
            "true_residual": true_val,
            "kriging_abs_err": abs(krig_pred_arr[k] - true_val),
            "mlp_abs_err": abs(mlp_pred[idx] - true_val),
            "gcn_abs_err": abs(gcn_pred[idx] - true_val),
        })

rec_df = pd.DataFrame(records)
print(f"{len(rec_df)} (event, seed) test observations across "
      f"{rec_df['seed'].nunique()} seeds\n")

print("=== Mean abs error by region, all three models ===")
print(rec_df.groupby("region")[["kriging_abs_err", "mlp_abs_err", "gcn_abs_err"]]
      .agg(["mean", "count"]))
print()

print("=== SBJ region specifically: paired comparison across models ===")
sbj = rec_df[rec_df["region"] == "SBJ"]
print(f"n = {len(sbj)} (event, seed) observations in SBJ\n")
for pair in [("kriging_abs_err", "gcn_abs_err"), ("mlp_abs_err", "gcn_abs_err"),
             ("kriging_abs_err", "mlp_abs_err")]:
    a, b = pair
    diff = sbj[a] - sbj[b]
    n_b_better = int((diff > 0).sum())
    n_a_better = int((diff < 0).sum())
    print(f"{a} vs {b}: {b} better on {n_b_better}/{len(sbj)}, "
          f"{a} better on {n_a_better}/{len(sbj)}, "
          f"mean diff = {diff.mean():+.4f}")

print("\n=== Worst 15 SBJ errors, all three models side by side ===")
worst_sbj = sbj.sort_values("kriging_abs_err", ascending=False).head(15)
print(worst_sbj[["seed", "station_id", "kriging_abs_err", "mlp_abs_err",
                  "gcn_abs_err"]].to_string(index=False))

rec_df.to_csv("validation/model_comparison_by_region.csv", index=False)
print("\nSaved validation/model_comparison_by_region.csv")