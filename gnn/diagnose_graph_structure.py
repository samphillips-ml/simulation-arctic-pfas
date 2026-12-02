# gnn/diagnose_graph_structure.py
# Diagnoses WHY the GCN isn't clearly beating MLP/kriging by examining:
#   1. Node degree distribution (how many real, non-self-loop neighbors
#      does each event have in the adjacency matrix)
#   2. Whether poorly-connected test-set nodes correlate with worse
#      per-seed GCN performance
#
# Run from repo root: python gnn/diagnose_graph_structure.py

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
ZERO_THRESHOLD = 1e-12  # connectivity below this counts as "no real edge"

# ---- Load data ----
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

# ---- 1. Degree distribution (real, non-self-loop connections per node) ----
real_degree = (A_full > ZERO_THRESHOLD).sum(axis=1)  # count of real neighbors
print("=== Node degree distribution (real neighbors, self-loop excluded) ===")
print(f"n = {n} events")
print(f"mean degree:   {real_degree.mean():.2f}")
print(f"median degree: {np.median(real_degree):.2f}")
print(f"min degree:    {real_degree.min()}  "
      f"(isolated nodes with 0 real neighbors: {(real_degree == 0).sum()})")
print(f"max degree:    {real_degree.max()}")
print(f"pct nodes with <=2 real neighbors: "
      f"{(real_degree <= 2).mean() * 100:.1f}%")
print(f"pct nodes with 0 real neighbors:   "
      f"{(real_degree == 0).mean() * 100:.1f}%")
print()

# Bucket by degree for a quick histogram-style view
buckets = [0, 1, 2, 5, 10, 20, 50, n]
labels = []
counts = []
for i in range(len(buckets) - 1):
    lo, hi = buckets[i], buckets[i + 1]
    if i == 0:
        mask = real_degree == 0
        labels.append("0")
    else:
        mask = (real_degree > lo) & (real_degree <= hi)
        labels.append(f"{lo+1}-{hi}")
    counts.append(int(mask.sum()))
print("degree histogram:")
for lab, cnt in zip(labels, counts):
    bar = "#" * int(cnt / max(counts) * 40)
    print(f"  {lab:8s} {cnt:4d}  {bar}")
print()

# ---- 2. Build A_norm for GCN training (same as main scripts) ----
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


# ---- 3. Per-seed: does GCN win/lose correlate with test-set avg degree? ----
print("=== Per-seed: test-set avg real-degree vs GCN-MLP performance gap ===")
rows = []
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
    r_gcn = train_one(GCN(A_norm, len(FEATURES)), X, y, tr_m, va_m, te_m)

    test_avg_degree = real_degree[te].mean()
    # avg connectivity from each test node to TRAINING nodes specifically
    # (this is what the GCN can actually use at inference for these nodes)
    test_to_train_degree = (A_full[np.ix_(te, tr)] > ZERO_THRESHOLD).sum(axis=1).mean()

    gcn_minus_mlp = r_gcn - r_mlp  # negative = GCN better
    rows.append({
        "seed": seed,
        "test_avg_degree_all": test_avg_degree,
        "test_avg_degree_to_train": test_to_train_degree,
        "mlp_rmse": r_mlp,
        "gcn_rmse": r_gcn,
        "gcn_minus_mlp": gcn_minus_mlp,
    })
    print(f"seed {seed:2d}  test_avg_deg(all)={test_avg_degree:5.1f}  "
          f"test_avg_deg(to_train)={test_to_train_degree:5.1f}  "
          f"mlp={r_mlp:.4f}  gcn={r_gcn:.4f}  "
          f"gcn-mlp={gcn_minus_mlp:+.4f}")

result_df = pd.DataFrame(rows)
print()
corr = result_df["test_avg_degree_to_train"].corr(result_df["gcn_minus_mlp"])
print(f"Correlation (test-set avg degree to train nodes) vs (GCN-MLP RMSE diff): "
      f"r = {corr:.3f}")
print("(negative r would mean: MORE test-node connectivity to train set -> "
      "GCN does relatively BETTER than MLP -- i.e. the graph only helps "
      "when test nodes actually have real neighbors to draw on)")