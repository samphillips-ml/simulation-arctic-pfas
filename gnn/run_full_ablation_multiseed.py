# gnn/run_full_ablation_multiseed.py
# Runs ALL FIVE models (mean_offset, linear, mlp, gcn, kriging) on the
# IDENTICAL station split for each seed, so every comparison is paired
# and apples-to-apples -- no separate scripts with independently
# constructed splits.
#
# Run from repo root: python gnn/run_full_ablation_multiseed.py
# Requires: pykrige, torch (both already installed per earlier runs)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pykrige.ok import OrdinaryKriging

# ---------------- CONFIG ----------------
RESIDUALS_CSV = "validation/obs_vs_sim_residuals.csv"
CONN_6MO = "validation/transport_connectivity_6mo.npz"
CONN_12MO = "validation/transport_connectivity_12mo.npz"
RESIDUAL_COL = "residual"
LAT_COL = "lat"
LON_COL = "lon"
FEATURES = ["river_dist_km", "years_since_spinup",
            "sin_month", "cos_month", "grad_magnitude"]
HIDDEN = 16
EPOCHS = 500
LR = 1e-2
WEIGHT_DECAY = 1e-3
ROUND_DECIMALS = 4
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
N_SEEDS = 20
SEEDS = list(range(N_SEEDS))
VARIOGRAM_MODELS = ["spherical", "exponential", "gaussian"]
# -----------------------------------------

# ---- Load data once ----
df = pd.read_csv(RESIDUALS_CSV)
if "matched_cell_is_land" in df.columns:
    df = df[df["matched_cell_is_land"] == False].reset_index(drop=True)

df["station_key"] = (
    df[LAT_COL].round(ROUND_DECIMALS).astype(str) + "_" +
    df[LON_COL].round(ROUND_DECIMALS).astype(str)
)

d6 = np.load(CONN_6MO)
d12 = np.load(CONN_12MO)
conn6, conn12 = d6["conn"], d12["conn"]
sta_lat, sta_lon = d6["lat"], d6["lon"]
station_order = [
    f"{round(la, ROUND_DECIMALS)}_{round(lo, ROUND_DECIMALS)}"
    for la, lo in zip(sta_lat, sta_lon)
]
sta_idx = {s: i for i, s in enumerate(station_order)}

in_conn = df["station_key"].isin(sta_idx.keys())
n_dropped = (~in_conn).sum()
if n_dropped:
    print(f"WARNING: dropping {n_dropped} rows -- station not in connectivity matrix")
df = df[in_conn].reset_index(drop=True)

all_stations = sorted(df["station_key"].unique())
print(f"{len(df)} rows, {len(all_stations)} unique stations, "
      f"running {N_SEEDS} splits\n")

n = len(df)
ev_sta = df["station_key"].map(sta_idx).values.astype(int)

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


class GCN(nn.Module):
    def __init__(self, adj, n_features):
        super().__init__()
        self.adj = adj
        self.l1 = nn.Linear(n_features, HIDDEN)
        self.l2 = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        h = torch.relu(self.adj @ self.l1(x))
        return (self.adj @ self.l2(h)).squeeze(-1)


class LinearReg(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.l = nn.Linear(n_features, 1)

    def forward(self, x):
        return self.l(x).squeeze(-1)


def rmse_masked(pred, y, mask):
    return torch.sqrt(((pred[mask] - y[mask]) ** 2).mean()).item()


def rmse_np(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def train_one(model, X, y, tr_m, va_m, te_m):
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best_va, best_te = float("inf"), None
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
            v = rmse_masked(pred, y, va_m)
            if v < best_va:
                best_va, best_te = v, rmse_masked(pred, y, te_m)
    return best_te


def kriging_test_rmse(train_df, val_df, test_df):
    best_model, best_val_rmse = None, float("inf")
    for vmodel in VARIOGRAM_MODELS:
        try:
            ok = OrdinaryKriging(
                train_df[LON_COL].values, train_df[LAT_COL].values,
                train_df[RESIDUAL_COL].values,
                variogram_model=vmodel, verbose=False, enable_plotting=False,
            )
            pred, _ = ok.execute(
                "points", val_df[LON_COL].values, val_df[LAT_COL].values
            )
            v_rmse = rmse_np(np.asarray(pred), val_df[RESIDUAL_COL].values)
            if v_rmse < best_val_rmse:
                best_val_rmse, best_model = v_rmse, vmodel
        except Exception:
            continue
    if best_model is None:
        return None
    trainval_df = pd.concat([train_df, val_df])
    ok = OrdinaryKriging(
        trainval_df[LON_COL].values, trainval_df[LAT_COL].values,
        trainval_df[RESIDUAL_COL].values,
        variogram_model=best_model, verbose=False, enable_plotting=False,
    )
    pred_test, _ = ok.execute(
        "points", test_df[LON_COL].values, test_df[LAT_COL].values
    )
    return rmse_np(np.asarray(pred_test), test_df[RESIDUAL_COL].values)


all_results = {"mean_offset": [], "linear": [], "mlp": [], "gcn": [], "kriging": []}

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

    # ---- torch models ----
    mu, sd = X_raw[tr].mean(0), X_raw[tr].std(0) + 1e-9
    X = torch.tensor((X_raw - mu) / sd, dtype=torch.float32)
    y = torch.tensor(y_raw, dtype=torch.float32)
    tr_m, va_m, te_m = torch.tensor(tr), torch.tensor(va), torch.tensor(te)

    const = y[tr_m].mean()
    r_mean = rmse_masked(torch.full_like(y, const.item()), y, te_m)
    r_linear = train_one(LinearReg(len(FEATURES)), X, y, tr_m, va_m, te_m)
    r_mlp = train_one(GCN(torch.eye(n), len(FEATURES)), X, y, tr_m, va_m, te_m)
    r_gcn = train_one(GCN(A_norm, len(FEATURES)), X, y, tr_m, va_m, te_m)

    # ---- kriging, same split ----
    train_df = df[tr]
    val_df = df[va]
    test_df = df[te]
    r_krig = kriging_test_rmse(train_df, val_df, test_df)

    all_results["mean_offset"].append(r_mean)
    all_results["linear"].append(r_linear)
    all_results["mlp"].append(r_mlp)
    all_results["gcn"].append(r_gcn)
    all_results["kriging"].append(r_krig)

    print(f"seed {seed:2d} -- mean {r_mean:.4f}  linear {r_linear:.4f}  "
          f"mlp {r_mlp:.4f}  gcn {r_gcn:.4f}  kriging {r_krig:.4f}")

print(f"\n--- test RMSE across {N_SEEDS} IDENTICAL station splits (mean +/- std) ---")
for name, vals in all_results.items():
    vals = np.array(vals)
    print(f"{name:12s} {vals.mean():.4f} +/- {vals.std():.4f}  "
          f"(min {vals.min():.4f}, max {vals.max():.4f})")

# ---- Paired comparisons, all vs GCN, same split per seed ----
gcn_vals = np.array(all_results["gcn"])

print(f"\n--- paired comparisons vs GCN (same split each seed) ---")
for name in ["mean_offset", "linear", "mlp", "kriging"]:
    other = np.array(all_results[name])
    diff = other - gcn_vals  # positive => GCN better (lower RMSE)
    n_gcn_wins = int((diff > 0).sum())
    n_other_wins = int((diff < 0).sum())
    n_ties = N_SEEDS - n_gcn_wins - n_other_wins
    print(f"GCN vs {name:12s}: GCN better {n_gcn_wins}/{N_SEEDS}, "
          f"{name} better {n_other_wins}/{N_SEEDS}, {n_ties} ties  "
          f"mean diff = {diff.mean():+.4f} +/- {diff.std():.4f}")

try:
    from scipy import stats
    print()
    for name in ["mean_offset", "linear", "mlp", "kriging"]:
        other = np.array(all_results[name])
        t_stat, p_val = stats.ttest_rel(other, gcn_vals)
        print(f"paired t-test GCN vs {name:12s}: t={t_stat:.3f}, p={p_val:.4f}")
    print("(n=20 paired seeds resampled from the same 177 events -- "
          "descriptive of consistency across splits, not an independent-data "
          "significance test)")
except ImportError:
    print("(scipy not available -- win-counts and mean-diffs above still valid)")