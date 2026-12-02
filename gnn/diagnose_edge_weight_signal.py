# gnn/diagnose_edge_weight_signal.py
# Follow-up to diagnose_graph_structure.py. That script showed degree
# (edge PRESENCE) isn't the bottleneck -- most nodes have 20-76 neighbors.
# This script checks whether edge WEIGHT MAGNITUDE carries usable signal,
# by:
#   1. Comparing weighted-degree (sum of connectivity) vs unweighted degree
#      -- are a few strong edges being diluted by many weak ones?
#   2. Building a "strict" adjacency that keeps only the TOP-K strongest
#      edges per node (instead of all edges above the near-zero threshold),
#      and re-running the GCN vs MLP comparison on that sparser-but-stronger
#      graph.
#
# Run from repo root: python gnn/diagnose_edge_weight_signal.py

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

RESIDUALS_CSV = "validation/obs_vs_sim_residuals.csv"
CONN_6MO = "validation/transport_connectivity_6mo.npz"
CONN_12MO = "validation/transport_connectivity_12mo.npz"
RESIDUAL_COL = "residual"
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
ZERO_THRESHOLD = 1e-12
TOP_K = 5  # keep only the K strongest edges per node in the "strict" graph

# ---- Load data (same as before) ----
df = pd.read_csv(RESIDUALS_CSV)
if "matched_cell_is_land" in df.columns:
    df = df[df["matched_cell_is_land"] == False].reset_index(drop=True)

df["station_key"] = (
    df["lat"].round(ROUND_DECIMALS).astype(str) + "_" +
    df["lon"].round(ROUND_DECIMALS).astype(str)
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
df = df[in_conn].reset_index(drop=True)

n = len(df)
ev_sta = df["station_key"].map(sta_idx).values.astype(int)

C = np.maximum(conn6, conn12)
C = np.maximum(C, C.T)
A_full = C[np.ix_(ev_sta, ev_sta)].astype(np.float64)
np.fill_diagonal(A_full, 0.0)

# ---- 1. Weighted vs unweighted degree: are strong edges being diluted? ----
weighted_degree = A_full.sum(axis=1)
unweighted_degree = (A_full > ZERO_THRESHOLD).sum(axis=1)
max_edge_weight = A_full.max(axis=1)

print("=== Edge weight concentration per node ===")
print(f"mean weighted degree (sum of edge weights): {weighted_degree.mean():.4f}")
print(f"mean unweighted degree (count of edges):     {unweighted_degree.mean():.2f}")
print(f"mean max single-edge weight per node:        {max_edge_weight.mean():.4f}")

# what fraction of a node's total weighted degree comes from its single
# strongest edge? high fraction = signal concentrated in a few edges,
# likely diluted by averaging over many weak ones
frac_from_top_edge = np.divide(
    max_edge_weight, weighted_degree,
    out=np.zeros_like(max_edge_weight), where=weighted_degree > 0
)
print(f"mean fraction of weighted-degree from single strongest edge: "
      f"{frac_from_top_edge.mean():.3f}")
print(f"  (near 1.0 = one edge dominates, signal likely diluted by averaging "
      f"over the other ~40 weak edges; near 0 = weight is spread evenly)")
print()

# ---- 2. Build a TOP-K strict graph: keep only strongest K edges per node ----
A_strict = np.zeros_like(A_full)
for i in range(n):
    row = A_full[i].copy()
    if TOP_K < n - 1:
        top_idx = np.argpartition(row, -TOP_K)[-TOP_K:]
        mask = np.zeros(n, dtype=bool)
        mask[top_idx] = True
        row[~mask] = 0.0
    A_strict[i] = row
# symmetrize the strict graph (union of both directions' top-K)
A_strict = np.maximum(A_strict, A_strict.T)

strict_degree = (A_strict > ZERO_THRESHOLD).sum(axis=1)
print(f"=== Strict (top-{TOP_K}) graph ===")
print(f"resulting mean degree after symmetrization: {strict_degree.mean():.2f} "
      f"(target was ~{TOP_K}-{2*TOP_K})")
print()

A_hat_strict = A_strict + np.eye(n)
deg_strict = A_hat_strict.sum(1)
D_inv_sqrt_strict = np.diag(1.0 / np.sqrt(deg_strict))
A_norm_strict = torch.tensor(
    D_inv_sqrt_strict @ A_hat_strict @ D_inv_sqrt_strict, dtype=torch.float32
)

# also rebuild the original full-graph A_norm for comparison in this run
A_hat_full = A_full + np.eye(n)
deg_full = A_hat_full.sum(1)
D_inv_sqrt_full = np.diag(1.0 / np.sqrt(deg_full))
A_norm_full = torch.tensor(
    D_inv_sqrt_full @ A_hat_full @ D_inv_sqrt_full, dtype=torch.float32
)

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


class LinearReg(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.l = nn.Linear(n_features, 1)

    def forward(self, x):
        return self.l(x).squeeze(-1)


def rmse_masked(pred, y, mask):
    return torch.sqrt(((pred[mask] - y[mask]) ** 2).mean()).item()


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


results = {"mlp": [], "gcn_full": [], "gcn_strict": []}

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
    tr_m, va_m, te_m = torch.tensor(tr), torch.tensor(va), torch.tensor(te)

    r_mlp = train_one(GCN(torch.eye(n), len(FEATURES)), X, y, tr_m, va_m, te_m)
    r_gcn_full = train_one(GCN(A_norm_full, len(FEATURES)), X, y, tr_m, va_m, te_m)
    r_gcn_strict = train_one(GCN(A_norm_strict, len(FEATURES)), X, y, tr_m, va_m, te_m)

    results["mlp"].append(r_mlp)
    results["gcn_full"].append(r_gcn_full)
    results["gcn_strict"].append(r_gcn_strict)

    print(f"seed {seed:2d}  mlp={r_mlp:.4f}  gcn_full={r_gcn_full:.4f}  "
          f"gcn_strict(top{TOP_K})={r_gcn_strict:.4f}")

print(f"\n=== summary across {N_SEEDS} seeds ===")
for name, vals in results.items():
    vals = np.array(vals)
    print(f"{name:20s} {vals.mean():.4f} +/- {vals.std():.4f}")

gcn_strict_vals = np.array(results["gcn_strict"])
mlp_vals = np.array(results["mlp"])
diff = mlp_vals - gcn_strict_vals
n_strict_wins = int((diff > 0).sum())
print(f"\ngcn_strict better than mlp on {n_strict_wins}/{N_SEEDS} seeds, "
      f"mean diff = {diff.mean():+.4f} +/- {diff.std():.4f}")
print("\nIf gcn_strict clearly beats gcn_full, weak-edge dilution was real "
      "and top-K filtering helps. If gcn_strict looks the same as gcn_full "
      "(or worse), dilution isn't the explanation either -- points more "
      "toward the effect (a)/(c): the connectivity signal itself may not "
      "predict shared residual bias at this n, independent of how the "
      "graph is constructed.")