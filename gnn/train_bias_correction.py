# gnn/train_bias_correction.py
# Run from repo root: python gnn/train_bias_correction.py
# Trains ablation ladder: mean offset, linear, MLP, GCN
# Plain ASCII. CPU is sufficient (177 nodes).

import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ---------------- CONFIG: FIX THESE PATHS IF NEEDED ----------------
RESIDUALS_CSV = "validation/obs_vs_sim_residuals.csv"
CONN_6MO = "validation/transport_connectivity_6mo.npz"
CONN_12MO = "validation/transport_connectivity_12mo.npz"
RESIDUAL_COL = "residual"
FEATURES = ["river_dist_km", "years_since_spinup",
            "sin_month", "cos_month", "grad_magnitude"]
SEED = 42
HIDDEN = 16
EPOCHS = 500
LR = 1e-2
WEIGHT_DECAY = 1e-3
ROUND_DECIMALS = 4  # precision for matching lat/lon to station keys
# ---------------------------------------------------------------------

rng = np.random.default_rng(SEED)
torch.manual_seed(SEED)

# ---- Load data ----
df = pd.read_csv(RESIDUALS_CSV)
print(f"{len(df)} rows loaded from {RESIDUALS_CSV}")

# Exclude any land-matched rows -- not physically meaningful
if "matched_cell_is_land" in df.columns:
    before = len(df)
    df = df[df["matched_cell_is_land"] == False].reset_index(drop=True)
    print(f"dropped {before - len(df)} land-matched rows, {len(df)} remain")

for c in FEATURES + [RESIDUAL_COL]:
    assert c in df.columns, f"missing column: {c}"

# Station key from lat/lon -- must match the rounding convention used
# when compute_transport_connectivity.py deduplicated stations
df["station_key"] = (
    df["lat"].round(ROUND_DECIMALS).astype(str) + "_" +
    df["lon"].round(ROUND_DECIMALS).astype(str)
)

# ---- Load connectivity matrices (saved as .npz with conn, dist, lat, lon) ----
d6 = np.load(CONN_6MO)
d12 = np.load(CONN_12MO)
conn6, conn12 = d6["conn"], d12["conn"]
sta_lat, sta_lon = d6["lat"], d6["lon"]

station_order = [
    f"{round(la, ROUND_DECIMALS)}_{round(lo, ROUND_DECIMALS)}"
    for la, lo in zip(sta_lat, sta_lon)
]
sta_idx = {s: i for i, s in enumerate(station_order)}

# ---- Load shared station split (see make_station_split.py) ----
SPLIT_CSV = "validation/station_split.csv"
split_df = pd.read_csv(SPLIT_CSV)
split_map = dict(zip(split_df["station_key"], split_df["split"]))

# ---- Apply ALL row filtering up front, before building A/X/y ----
before = len(df)
in_conn = df["station_key"].isin(sta_idx.keys())
in_split = df["station_key"].isin(split_map.keys())

n_dropped_conn = (~in_conn).sum()
n_dropped_split = (~in_split & in_conn).sum()
if n_dropped_conn:
    print(f"WARNING: dropping {n_dropped_conn} rows -- station not found "
          f"in connectivity matrix")
if n_dropped_split:
    print(f"WARNING: dropping {n_dropped_split} rows -- station not found "
          f"in {SPLIT_CSV} (re-run make_station_split.py if residuals CSV changed)")

df = df[in_conn & in_split].reset_index(drop=True)
print(f"{len(df)} of {before} rows remain after connectivity/split matching, "
      f"{df['station_key'].nunique()} unique stations")

n = len(df)
ev_sta = df["station_key"].map(sta_idx).values
assert not pd.isna(ev_sta).any(), "event station missing from matrix ordering"
ev_sta = ev_sta.astype(int)

# ---- Build event-level adjacency ----
C = np.maximum(conn6, conn12)
C = np.maximum(C, C.T)  # symmetrize
A = C[np.ix_(ev_sta, ev_sta)].astype(np.float64)
np.fill_diagonal(A, 0.0)

frac_zero = (A <= 1e-12).mean()
print(f"event-level adjacency sparsity: {frac_zero:.1%} of entries ~zero")

# Normalized adjacency with self-loops: D^-1/2 (A+I) D^-1/2
A_hat = A + np.eye(n)
deg = A_hat.sum(1)
D_inv_sqrt = np.diag(1.0 / np.sqrt(deg))
A_norm = torch.tensor(D_inv_sqrt @ A_hat @ D_inv_sqrt, dtype=torch.float32)

# ---- Features, target, and split masks ----
X_raw = df[FEATURES].values.astype(np.float64)
y_raw = df[RESIDUAL_COL].values.astype(np.float64)

df["split"] = df["station_key"].map(split_map)
tr = (df["split"] == "train").values
va = (df["split"] == "val").values
te = (df["split"] == "test").values
print(f"events -- train {tr.sum()}, val {va.sum()}, test {te.sum()}")

# Standardize using train stats only
mu, sd = X_raw[tr].mean(0), X_raw[tr].std(0) + 1e-9
X = torch.tensor((X_raw - mu) / sd, dtype=torch.float32)
y = torch.tensor(y_raw, dtype=torch.float32)
tr_m = torch.tensor(tr)
va_m = torch.tensor(va)
te_m = torch.tensor(te)


def rmse(pred, mask):
    return torch.sqrt(((pred[mask] - y[mask]) ** 2).mean()).item()


results = {}

# ---- Baseline 1: mean offset ----
const = y[tr_m].mean()
results["mean_offset"] = rmse(torch.full_like(y, const.item()), te_m)


# ---- Models 2-4 share a training loop ----
class GCN(nn.Module):
    def __init__(self, adj):
        super().__init__()
        self.adj = adj  # identity => plain MLP; A_norm => GCN
        self.l1 = nn.Linear(len(FEATURES), HIDDEN)
        self.l2 = nn.Linear(HIDDEN, 1)

    def forward(self, x):
        h = torch.relu(self.adj @ self.l1(x))
        return (self.adj @ self.l2(h)).squeeze(-1)


class LinearReg(nn.Module):
    def __init__(self):
        super().__init__()
        self.l = nn.Linear(len(FEATURES), 1)

    def forward(self, x):
        return self.l(x).squeeze(-1)


def train(model, name):
    opt = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    best_va, best_te, best_ep = float("inf"), None, -1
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
            v = rmse(pred, va_m)
            if v < best_va:
                best_va, best_te, best_ep = v, rmse(pred, te_m), ep
    print(f"{name:12s} best val RMSE {best_va:.4f} (epoch {best_ep}) -> test RMSE {best_te:.4f}")
    results[name] = best_te


train(LinearReg(), "linear")
train(GCN(torch.eye(n)), "mlp")
train(GCN(A_norm), "gcn")

print("\n--- test RMSE ladder ---")
for k, v in results.items():
    print(f"{k:12s} {v:.4f}")