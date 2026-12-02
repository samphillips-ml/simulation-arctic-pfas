# gnn/train_bias_correction_multiseed.py
# Same ablation ladder as train_bias_correction.py, but repeated across
# many station-level splits to get a distribution of test RMSE per model,
# rather than trusting a single split's result.
#
# Run from repo root: python gnn/train_bias_correction_multiseed.py

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

# ---------------- CONFIG ----------------
RESIDUALS_CSV = "validation/obs_vs_sim_residuals.csv"
CONN_6MO = "validation/transport_connectivity_6mo.npz"
CONN_12MO = "validation/transport_connectivity_12mo.npz"
RESIDUAL_COL = "residual"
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
# -----------------------------------------

# ---- Load data once ----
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
n_dropped = (~in_conn).sum()
if n_dropped:
    print(f"WARNING: dropping {n_dropped} rows -- station not in connectivity matrix")
df = df[in_conn].reset_index(drop=True)
print(f"{len(df)} rows, {df['station_key'].nunique()} unique stations, "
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
all_stations = df["station_key"].unique()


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


all_results = {"mean_offset": [], "linear": [], "mlp": [], "gcn": []}

for seed in SEEDS:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    stations = np.array(sorted(all_stations))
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

    const = y[tr_m].mean()
    all_results["mean_offset"].append(
        rmse_masked(torch.full_like(y, const.item()), y, te_m)
    )

    all_results["linear"].append(
        train_one(LinearReg(len(FEATURES)), X, y, tr_m, va_m, te_m)
    )
    all_results["mlp"].append(
        train_one(GCN(torch.eye(n), len(FEATURES)), X, y, tr_m, va_m, te_m)
    )
    all_results["gcn"].append(
        train_one(GCN(A_norm, len(FEATURES)), X, y, tr_m, va_m, te_m)
    )

    print(f"seed {seed:2d} done -- "
          f"mean {all_results['mean_offset'][-1]:.4f}  "
          f"linear {all_results['linear'][-1]:.4f}  "
          f"mlp {all_results['mlp'][-1]:.4f}  "
          f"gcn {all_results['gcn'][-1]:.4f}")

print(f"\n--- test RMSE across {N_SEEDS} station splits (mean +/- std) ---")
for name, vals in all_results.items():
    vals = np.array(vals)
    print(f"{name:12s} {vals.mean():.4f} +/- {vals.std():.4f}  "
          f"(min {vals.min():.4f}, max {vals.max():.4f})")

# ---- Paired comparison: does GCN beat MLP on the SAME split, not just on average? ----
gcn_vals = np.array(all_results["gcn"])
mlp_vals = np.array(all_results["mlp"])
diff = mlp_vals - gcn_vals  # positive => GCN better (lower RMSE) on that seed
n_gcn_wins = int((diff > 0).sum())
n_mlp_wins = int((diff < 0).sum())
n_ties = N_SEEDS - n_gcn_wins - n_mlp_wins

print(f"\n--- paired GCN vs MLP, same split per seed ---")
print(f"GCN better on {n_gcn_wins}/{N_SEEDS} seeds, "
      f"MLP better on {n_mlp_wins}/{N_SEEDS} seeds, {n_ties} ties")
print(f"mean(MLP RMSE - GCN RMSE) = {diff.mean():.4f} +/- {diff.std():.4f}  "
      f"(positive = GCN better on average)")

try:
    from scipy import stats
    t_stat, p_val = stats.ttest_rel(mlp_vals, gcn_vals)
    print(f"paired t-test: t={t_stat:.3f}, p={p_val:.4f} "
          f"(n={N_SEEDS} paired seeds -- treat as descriptive, not confirmatory, "
          f"given seeds are not independent draws of new data)")
except ImportError:
    print("(scipy not available -- skipping paired t-test, "
          "win-count and mean-diff above are still valid)")

print("\nNote: compare against kriging RMSE from train_kriging_baseline.py "
      "(currently single-split only -- consider a matching multi-seed "
      "version if this ladder shows high variance across seeds).")