# gnn/train_handdesigned_graph.py
# Tests the core GCN hypothesis directly, WITHOUT relying on the
# TOPAZ4-pulse-derived connectivity matrix. Instead, the graph is
# hand-constructed from domain knowledge: stations are labeled as
# belonging to the Transpolar Drift (TAD) or North American Current (NAC),
# and the adjacency is simply: same-label = connected (weight 1),
# different-label = disconnected (weight 0). Stations 90/91 (ambiguous)
# and all other unlabeled stations are EXCLUDED from this analysis.
#
# This isolates the question "does knowing which circulation regime a
# station belongs to help bias correction" from the separate question of
# whether the TOPAZ4-derived pulse experiment accurately computes
# connectivity -- the two were previously confounded.
#
# Run from repo root: python gnn/train_handdesigned_graph.py

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from pykrige.ok import OrdinaryKriging

RESIDUALS_CSV = "validation/obs_vs_sim_residuals.csv"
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

# ---- Station index -> label, per the hand assignment ----
# NOTE: these are indices into the SAME station ordering used by
# transport_connectivity_6mo.npz (station i's lat/lon = d6['lat'][i], d6['lon'][i]).
# We need that ordering here purely to map station index -> (lat, lon) ->
# station_key, since the residuals CSV has no station index column.
CONN_REF = "validation/transport_connectivity_6mo.npz"  # just used for lat/lon lookup

NAC_INDICES = [0,1,3,5,6,7,9,12,16,25,38,44,53,69,73,76,78,79,83,89,93,94,95,96,97,98]
TAD_INDICES = [17,35,43,48,49,54,70,71,75,87,92,101,102,103,105,106,107,108,109,110,
               111,112,113,114,116,117,121]
# 90, 91 deliberately excluded (ambiguous)

d_ref = np.load(CONN_REF)
ref_lat, ref_lon = d_ref["lat"], d_ref["lon"]

def station_key(la, lo):
    return f"{round(la, ROUND_DECIMALS)}_{round(lo, ROUND_DECIMALS)}"

nac_keys = {station_key(ref_lat[i], ref_lon[i]) for i in NAC_INDICES}
tad_keys = {station_key(ref_lat[i], ref_lon[i]) for i in TAD_INDICES}
overlap = nac_keys & tad_keys
if overlap:
    print(f"WARNING: {len(overlap)} station keys appear in BOTH lists -- check indices")

label_map = {}
for k in nac_keys:
    label_map[k] = "NAC"
for k in tad_keys:
    label_map[k] = "TAD"

print(f"{len(nac_keys)} NAC stations, {len(tad_keys)} TAD stations "
      f"({len(label_map)} total labeled)")

# ---- Load residuals, restrict to only labeled stations ----
df = pd.read_csv(RESIDUALS_CSV)
if "matched_cell_is_land" in df.columns:
    df = df[df["matched_cell_is_land"] == False].reset_index(drop=True)

df["station_key"] = (
    df[LAT_COL].round(ROUND_DECIMALS).astype(str) + "_" +
    df[LON_COL].round(ROUND_DECIMALS).astype(str)
)

before = len(df)
df = df[df["station_key"].isin(label_map.keys())].reset_index(drop=True)
print(f"{len(df)} of {before} events retained (only NAC/TAD-labeled stations)")

df["group"] = df["station_key"].map(label_map)
print(df["group"].value_counts().to_string())

n = len(df)
if n < 20:
    raise SystemExit(
        f"Only {n} events in the labeled subset -- too few to run a "
        f"meaningful train/val/test split. Check station index list against "
        f"the residuals CSV's actual stations before proceeding."
    )

# ---- Hand-designed adjacency: same-group = 1, different-group = 0 ----
group_arr = df["group"].values
A = (group_arr[:, None] == group_arr[None, :]).astype(np.float64)
np.fill_diagonal(A, 0.0)

n_nac = (group_arr == "NAC").sum()
n_tad = (group_arr == "TAD").sum()
print(f"event-level: {n_nac} NAC events, {n_tad} TAD events")

A_hat = A + np.eye(n)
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

    if tr.sum() < 5 or va.sum() < 3 or te.sum() < 3:
        print(f"seed {seed:2d} SKIPPED -- split too small "
              f"(train={tr.sum()}, val={va.sum()}, test={te.sum()})")
        continue

    mu, sd = X_raw[tr].mean(0), X_raw[tr].std(0) + 1e-9
    X = torch.tensor((X_raw - mu) / sd, dtype=torch.float32)
    y = torch.tensor(y_raw, dtype=torch.float32)
    tr_m, va_m, te_m = torch.tensor(tr), torch.tensor(va), torch.tensor(te)

    const = y[tr_m].mean()
    r_mean = rmse_masked(torch.full_like(y, const.item()), y, te_m)
    r_linear = train_one(LinearReg(len(FEATURES)), X, y, tr_m, va_m, te_m)
    r_mlp = train_one(GCN(torch.eye(n), len(FEATURES)), X, y, tr_m, va_m, te_m)
    r_gcn = train_one(GCN(A_norm, len(FEATURES)), X, y, tr_m, va_m, te_m)

    train_df = df[tr]
    val_df = df[va]
    test_df = df[te]
    r_krig = kriging_test_rmse(train_df, val_df, test_df)
    if r_krig is None:
        print(f"seed {seed:2d} kriging FAILED, skipping this seed entirely")
        continue

    all_results["mean_offset"].append(r_mean)
    all_results["linear"].append(r_linear)
    all_results["mlp"].append(r_mlp)
    all_results["gcn"].append(r_gcn)
    all_results["kriging"].append(r_krig)

    print(f"seed {seed:2d} -- mean {r_mean:.4f}  linear {r_linear:.4f}  "
          f"mlp {r_mlp:.4f}  gcn {r_gcn:.4f}  kriging {r_krig:.4f}")

n_completed = len(all_results["gcn"])
print(f"\n--- test RMSE across {n_completed} completed splits (hand-designed TAD/NAC graph) ---")
for name, vals in all_results.items():
    vals = np.array(vals)
    if len(vals) == 0:
        print(f"{name:12s} no completed seeds")
        continue
    print(f"{name:12s} {vals.mean():.4f} +/- {vals.std():.4f}  "
          f"(min {vals.min():.4f}, max {vals.max():.4f})")

if n_completed >= 5:
    gcn_vals = np.array(all_results["gcn"])
    print(f"\n--- paired comparisons vs GCN ---")
    for name in ["mean_offset", "linear", "mlp", "kriging"]:
        other = np.array(all_results[name])
        diff = other - gcn_vals
        n_gcn_wins = int((diff > 0).sum())
        n_other_wins = int((diff < 0).sum())
        print(f"GCN vs {name:12s}: GCN better {n_gcn_wins}/{n_completed}, "
              f"{name} better {n_other_wins}/{n_completed}  "
              f"mean diff = {diff.mean():+.4f} +/- {diff.std():.4f}")
else:
    print(f"\nOnly {n_completed} completed seeds -- too few for a reliable "
          f"paired comparison. This subset (54 labeled stations) may be too "
          f"small once split three ways. Consider fewer splits or a "
          f"different split ratio if this keeps happening.")