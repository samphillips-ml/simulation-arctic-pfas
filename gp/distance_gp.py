# gp/distance_gp.py
# Distance-only GP baseline for the PFOA bias-correction residuals, written
# in numpy/scipy only.
#   K = s2 * exp(-D / ell) + c + nugget * I,   D = chordal distance (km)
# Hyperparameters fitted by minimizing the negative log marginal likelihood
# over log parameters (multi-start L-BFGS-B). Evaluated by
#   (a) leave-one-station-out (LOSO), closed form from K^{-1}, one block per
#       station, hyperparameters fixed at the full-data fit, against a
#       leave-station-out mean baseline;
#   (b) the same 20 station-level 70/15/15 splits as
#       gnn/run_full_ablation_multiseed.py (GP fitted on train+val, as the
#       kriging baseline is; mean-offset baseline from train only, as there).
# Run from repo root: .pfas-sim/bin/python gp/distance_gp.py

import sys
import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve, solve
from scipy.optimize import minimize

sys.path.insert(0, "gp")
from gp_common import (load_residuals, chordal_km, station_split, SEEDS,
                       RESIDUAL_COL)

OUT_CSV = "gp/distance_gp_splits.csv"
JITTER = 1e-10


def kernel(D, s2, ell, c, nug):
    K = s2 * np.exp(-D / ell) + c
    K[np.diag_indices_from(K)] += nug + JITTER
    return K


def nll(theta, D, y):
    s2, ell, c, nug = np.exp(theta)
    K = kernel(D, s2, ell, c, nug)
    try:
        cf = cho_factor(K, lower=True, check_finite=False)
    except np.linalg.LinAlgError:
        return 1e25
    alpha = cho_solve(cf, y, check_finite=False)
    logdet = 2.0 * np.sum(np.log(np.diag(cf[0])))
    return 0.5 * y @ alpha + 0.5 * logdet + 0.5 * len(y) * np.log(2 * np.pi)


def fit(D, y, n_restarts_extra=0, seed=0):
    """Multi-start L-BFGS-B on log hyperparameters. Returns (params, nll)."""
    v = y.var(ddof=1)
    starts = []
    for f_s2 in (0.2, 0.8):
        for ell0 in (100.0, 500.0, 2000.0):
            starts.append([f_s2 * v, ell0, 0.05 * v, (1 - f_s2) * v])
    rng = np.random.default_rng(seed)
    for _ in range(n_restarts_extra):
        starts.append([v * 10 ** rng.uniform(-2, 0.5), 10 ** rng.uniform(1.5, 3.7),
                       v * 10 ** rng.uniform(-3, 0), v * 10 ** rng.uniform(-2, 0.5)])
    bounds = [(np.log(1e-8), np.log(1e3 * v)),      # s2
              (np.log(10.0), np.log(2e4)),           # ell (km)
              (np.log(1e-10), np.log(1e3 * v)),      # c
              (np.log(1e-8), np.log(1e3 * v))]       # nugget
    best = None
    for s0 in starts:
        res = minimize(nll, np.log(s0), args=(D, y), method="L-BFGS-B",
                       bounds=bounds)
        if best is None or res.fun < best.fun:
            best = res
    return np.exp(best.x), float(best.fun)


def gp_predict(D_tr, D_te_tr, y_tr, p):
    s2, ell, c, nug = p
    K = kernel(D_tr, s2, ell, c, nug)
    Ks = s2 * np.exp(-D_te_tr / ell) + c
    cf = cho_factor(K, lower=True, check_finite=False)
    return Ks @ cho_solve(cf, y_tr, check_finite=False)


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


# ======================================================================
df = load_residuals()
y = df[RESIDUAL_COL].values.astype(float)
n = len(y)
D = chordal_km(df["lat"].values, df["lon"].values)
sid = df["station_id"].values

# ---------------- full-data fit ----------------
p_full, nll_full = fit(D, y, n_restarts_extra=10)
s2, ell, c, nug = p_full
print("\n=== Full-data fit: K = s2*exp(-D/ell) + c + nugget*I ===")
print(f"s2      = {s2:.6f}  (ng/L)^2")
print(f"ell     = {ell:.1f}  km")
print(f"c       = {c:.6f}  (ng/L)^2")
print(f"nugget  = {nug:.6f}  (ng/L)^2")
print(f"spatial fraction s2/(s2+nugget) = {s2/(s2+nug):.3f}")
print(f"sample variance of residuals    = {y.var(ddof=1):.6f}")
print(f"NLL     = {nll_full:.3f}   (n={n})")
# reference: NLL of a pure-noise model (s2=0, c=0) for scale
nll_noise = nll(np.log([1e-8, 1000.0, 1e-10, y.var()]), D, y)
print(f"NLL of iid-noise model with variance = sample variance: {nll_noise:.3f}")

# ---------------- leave-one-station-out, closed form ----------------
K = kernel(D, s2, ell, c, nug)
Kinv = np.linalg.inv(K)
Kinv_y = Kinv @ y
pred_loso = np.empty(n)
pred_mean = np.empty(n)
for s in np.unique(sid):
    S = np.where(sid == s)[0]
    # block leave-out: mu_S = y_S - (Kinv_SS)^-1 (Kinv y)_S
    pred_loso[S] = y[S] - solve(Kinv[np.ix_(S, S)], Kinv_y[S], assume_a="pos")
    pred_mean[S] = y[sid != s].mean()
rm_loso, rm_mean = rmse(pred_loso, y), rmse(pred_mean, y)
mae_loso = float(np.mean(np.abs(pred_loso - y)))
mae_mean = float(np.mean(np.abs(pred_mean - y)))
print("\n=== Leave-one-station-out (123 folds, hyperparameters fixed at full fit) ===")
print(f"distance GP    : RMSE={rm_loso:.4f}  MAE={mae_loso:.4f}")
print(f"LOSO mean      : RMSE={rm_mean:.4f}  MAE={mae_mean:.4f}")
print(f"RMSE ratio GP/mean = {rm_loso/rm_mean:.3f}")
sq_gp = (pred_loso - y) ** 2
sq_mn = (pred_mean - y) ** 2
sbj = df["is_sbj"].values
print(f"SBJ events   : GP RMSE={np.sqrt(sq_gp[sbj].mean()):.4f}  "
      f"mean RMSE={np.sqrt(sq_mn[sbj].mean()):.4f}  (n={sbj.sum()})")
print(f"non-SBJ      : GP RMSE={np.sqrt(sq_gp[~sbj].mean()):.4f}  "
      f"mean RMSE={np.sqrt(sq_mn[~sbj].mean()):.4f}  (n={(~sbj).sum()})")

# ---------------- the 20 ablation splits ----------------
all_stations = sorted(df["station_key"].unique())
print(f"\n=== Same 20 station splits as gnn/run_full_ablation_multiseed.py "
      f"({len(all_stations)} stations) ===")
rows = []
for seed in SEEDS:
    tr_s, va_s, te_s = station_split(all_stations, seed)
    tr = df["station_key"].isin(tr_s).values
    va = df["station_key"].isin(va_s).values
    te = df["station_key"].isin(te_s).values
    fitm = tr | va                               # GP fitted on train+val
    p, nl = fit(D[np.ix_(fitm, fitm)], y[fitm])
    pred = gp_predict(D[np.ix_(fitm, fitm)], D[np.ix_(te, fitm)], y[fitm], p)
    r_gp = rmse(pred, y[te])
    r_mean = rmse(np.full(te.sum(), y[tr].mean()), y[te])   # train-only mean
    # GP fitted on train only, for reference
    p_tr, _ = fit(D[np.ix_(tr, tr)], y[tr])
    r_gp_tr = rmse(gp_predict(D[np.ix_(tr, tr)], D[np.ix_(te, tr)], y[tr], p_tr),
                   y[te])
    rows.append(dict(seed=seed, n_train_ev=int(tr.sum()), n_val_ev=int(va.sum()),
                     n_test_ev=int(te.sum()), rmse_mean_offset=r_mean,
                     rmse_gp_trainval=r_gp, rmse_gp_trainonly=r_gp_tr,
                     s2=p[0], ell_km=p[1], c=p[2], nugget=p[3],
                     spatial_frac=p[0] / (p[0] + p[3]), nll=nl))
    print(f"seed {seed:2d} -- mean {r_mean:.4f}  gp(train+val) {r_gp:.4f}  "
          f"gp(train) {r_gp_tr:.4f}   ell={p[1]:7.1f}km  sf={p[0]/(p[0]+p[3]):.2f}")
res = pd.DataFrame(rows)
res.to_csv(OUT_CSV, index=False)
print(f"\n--- test RMSE across 20 splits (mean +/- std, min, max) ---")
for col, name in [("rmse_mean_offset", "mean_offset"),
                  ("rmse_gp_trainval", "distance GP (train+val)"),
                  ("rmse_gp_trainonly", "distance GP (train only)")]:
    v = res[col].values
    print(f"{name:26s} {v.mean():.4f} +/- {v.std():.4f}  "
          f"(min {v.min():.4f}, max {v.max():.4f})")
d = res["rmse_gp_trainval"] - res["rmse_mean_offset"]
print(f"paired GP - mean_offset: {d.mean():+.4f} +/- {d.std():.4f}; "
      f"GP better in {(d < 0).sum()}/20 splits")
print(f"per-split hyperparameters: ell median={res['ell_km'].median():.0f} km "
      f"(min {res['ell_km'].min():.0f}, max {res['ell_km'].max():.0f}); "
      f"spatial frac median={res['spatial_frac'].median():.2f}")
print(f"per-split results saved to {OUT_CSV}")
