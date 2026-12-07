# gp/gp_ladder_integrated.py
# Second ladder, station-level latent formulation, time-integrated connectivity.
#   z ~ N(0, s2_t * (I + a*C)^T (I + a*C))  per STATION (123),
#   events see it through the indicator matrix M (177 x 123): K_trans = M T M^T,
#   so a station with several events is counted once.
#   C: directional exposure connectivity (rows = source, cols = destination),
#   diagonal 0, normalized by its max.
#   distance term as before: s2_d * exp(-D/ell), D chordal km; plus c + nugget*I.
# Rows: dist (reference), trans_int12, trans_int6, dist+trans_int12, dist+trans_int6.
# Evaluation identical to gp/gp_ladder.py (full fit NLL, ΔNLL vs dist, LOSO
# with full-fit hyperparameters, the 20 station splits fit on train and on
# train+val; RMSE all / SBJ / non-SBJ). For the sum kernels also reports the
# share of transported covariance on station pairs > 500 km apart and the
# pre-registered pass/fail rule:
#   pass iff ΔNLL vs dist >= 2 AND split RMSE (train+val) <= dist overall AND on SBJ.
# Run from repo root:
#   .pfas-sim/bin/python gp/gp_ladder_integrated.py --c12 <npz> --c6 <npz> [--key exposure] [--out gp/results/ladder_int]

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import time
import argparse
import itertools
import numpy as np
import pandas as pd
import multiprocessing as mp
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

sys.path.insert(0, "gp")
from gp_common import load_residuals, chordal_km, station_split, SEEDS, RESIDUAL_COL

ap = argparse.ArgumentParser()
ap.add_argument("--c12", default="gp/results/exposure_12mo_mean.npz")
ap.add_argument("--c6", default="gp/results/exposure_6mo_mean.npz")
ap.add_argument("--key", default="exposure", help="array name inside the npz")
ap.add_argument("--out", default="gp/results/ladder_int", help="output prefix")
ap.add_argument("--n-seeds", type=int, default=len(SEEDS))
ap.add_argument("--workers", type=int, default=0)
ARGS = ap.parse_args()

JITTER = 1e-10
N_STARTS_FULL = 16
N_STARTS_SPLIT = 5
N_WORKERS = ARGS.workers or max(1, min(int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count() or 4)), 16))
FAR_KM = 500.0

# ---------------- data ----------------
df = load_residuals(verbose=False)
y = df[RESIDUAL_COL].values.astype(float)
n = len(y)
sid = df["station_id"].values
sbj = df["is_sbj"].values
n_sta = int(sid.max()) + 1
M = np.zeros((n, n_sta))
M[np.arange(n), sid] = 1.0
D = chordal_km(df["lat"].values, df["lon"].values)                    # event level
VAR_Y = y.var(ddof=1)


def load_station_C(path, key):
    z = np.load(path)
    Cs = np.asarray(z[key], dtype=float).copy()
    assert Cs.shape == (n_sta, n_sta), Cs.shape
    np.fill_diagonal(Cs, 0.0)
    Cs /= Cs.max()
    return Cs, z["lat"], z["lon"]


C12, sta_lat, sta_lon = load_station_C(ARGS.c12, ARGS.key)
C6, _, _ = load_station_C(ARGS.c6, ARGS.key)
Ds = chordal_km(sta_lat, sta_lon)                                    # station level
C_MATS = {"int12": C12, "int6": C6}
EYE_S = np.eye(n_sta)

MODELS = [
    dict(name="dist",            dist=True,  trans=None),
    dict(name="trans_int12",     dist=False, trans="int12"),
    dict(name="trans_int6",      dist=False, trans="int6"),
    dict(name="dist+trans_int12", dist=True, trans="int12"),
    dict(name="dist+trans_int6",  dist=True, trans="int6"),
]
MODEL_BY_NAME = {m["name"]: m for m in MODELS}
BOUNDS = {"s2_d": (1e-8, 1e3 * VAR_Y), "ell_km": (10.0, 2e4),
          "s2_t": (1e-8, 1e3 * VAR_Y), "a": (1e-3, 1e4),
          "c": (1e-10, 1e3 * VAR_Y), "nugget": (1e-8, 1e3 * VAR_Y)}
START_GRID = {"s2_d": [0.2 * VAR_Y, 0.8 * VAR_Y], "ell_km": [100.0, 500.0, 2000.0],
              "s2_t": [0.2 * VAR_Y, 0.8 * VAR_Y], "a": [1.0, 10.0, 100.0],
              "c": [0.05 * VAR_Y], "nugget": [0.5 * VAR_Y]}


def param_names(m):
    names = []
    if m["dist"]:
        names += ["s2_d", "ell_km"]
    if m["trans"]:
        names += ["s2_t", "a"]
    return names + ["c", "nugget"]


def transport_station_cov(m, p):
    B = EYE_S + p["a"] * C_MATS[m["trans"]]
    return p["s2_t"] * (B.T @ B)


def kernel_full(m, p):
    K = np.full((n, n), p["c"])
    if m["dist"]:
        K += p["s2_d"] * np.exp(-D / p["ell_km"])
    if m["trans"]:
        K += M @ transport_station_cov(m, p) @ M.T
    K[np.diag_indices(n)] += p["nugget"] + JITTER
    return K


def nll_from_K(K, yv):
    cf = cho_factor(K, lower=True, check_finite=False)
    quad = yv @ cho_solve(cf, yv, check_finite=False)
    logdet = 2.0 * np.sum(np.log(np.diag(cf[0])))
    return 0.5 * quad + 0.5 * logdet + 0.5 * len(yv) * np.log(2 * np.pi)


def unpack(m, theta):
    return dict(zip(param_names(m), np.exp(theta)))


def nll(theta, m, idx):
    K = kernel_full(m, unpack(m, theta))[np.ix_(idx, idx)]
    try:
        return nll_from_K(K, y[idx])
    except (np.linalg.LinAlgError, ValueError):
        return 1e25


def fit(m, idx, n_starts, warm=None, seed=0):
    names = param_names(m)
    rng = np.random.default_rng(seed)
    grid = list(itertools.product(*[START_GRID[k] for k in names]))
    if len(grid) > n_starts:
        grid = [grid[i] for i in rng.choice(len(grid), n_starts, replace=False)]
    starts = [np.log(np.array(g, dtype=float)) for g in grid]
    if warm is not None:
        w = np.log(np.array([warm[k] for k in names]))
        starts = [w] + [w + rng.normal(0, 0.5, len(names)) for _ in range(2)] + starts
    lo = np.log([BOUNDS[k][0] for k in names])
    hi = np.log([BOUNDS[k][1] for k in names])
    best = None
    for s0 in starts:
        res = minimize(nll, np.clip(s0, lo, hi), args=(m, idx), method="L-BFGS-B",
                       bounds=list(zip(lo, hi)))
        if best is None or res.fun < best.fun:
            best = res
    p = unpack(m, best.x)
    return p, float(nll_from_K(kernel_full(m, p)[np.ix_(idx, idx)], y[idx]))


def predict(m, p, tr, te):
    K = kernel_full(m, p)
    cf = cho_factor(K[np.ix_(tr, tr)], lower=True, check_finite=False)
    return K[np.ix_(te, tr)] @ cho_solve(cf, y[tr], check_finite=False)


def rmse(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else np.nan


def far_pair_shares(m, p):
    """Transported covariance on station pairs > FAR_KM apart."""
    T = transport_station_cov(m, p)
    off = ~np.eye(n_sta, dtype=bool)
    far = off & (Ds > FAR_KM)
    near = off & (Ds <= FAR_KM)
    out = dict(trans_offdiag_mass_far_share=np.abs(T[far]).sum() / max(np.abs(T[off]).sum(), 1e-300),
               trans_cov_mean_far=T[far].mean(), trans_cov_mean_near=T[near].mean())
    if m["dist"]:
        Kd = p["s2_d"] * np.exp(-Ds / p["ell_km"])
        out["trans_share_of_total_cov_far"] = T[far].sum() / max((T[far] + Kd[far]).sum(), 1e-300)
        out["trans_share_of_total_cov_near"] = T[near].sum() / max((T[near] + Kd[near]).sum(), 1e-300)
        out["dist_cov_mean_far"] = Kd[far].mean()
    return out


def task_full(name):
    p, nl = fit(MODEL_BY_NAME[name], np.arange(n), N_STARTS_FULL)
    return name, p, nl


def task_loso(args):
    name, p = args
    m = MODEL_BY_NAME[name]
    pred = np.empty(n)
    for s in np.unique(sid):
        te = np.where(sid == s)[0]
        tr = np.where(sid != s)[0]
        pred[te] = predict(m, p, tr, te)
    return name, pred


def task_split(args):
    name, seed, warm, all_stations = args
    m = MODEL_BY_NAME[name]
    tr_s, va_s, te_s = station_split(all_stations, seed)
    tr = np.where(df["station_key"].isin(tr_s).values)[0]
    va = np.where(df["station_key"].isin(va_s).values)[0]
    te = np.where(df["station_key"].isin(te_s).values)[0]
    trva = np.sort(np.concatenate([tr, va]))
    rows = []
    for fit_name, fidx in (("train", tr), ("trainval", trva)):
        p, nl = fit(m, fidx, N_STARTS_SPLIT, warm=warm, seed=seed)
        pred = predict(m, p, fidx, te)
        for e, pr in zip(te, pred):
            rows.append(dict(model=name, seed=seed, fit=fit_name, event=int(e),
                             station_id=int(sid[e]), is_sbj=bool(sbj[e]), y=y[e], pred=pr))
        rows[-1].update({f"hp_{k}": v for k, v in p.items()})
        rows[-1]["fit_nll"] = nl
    return rows


def summarize_preds(d):
    per_seed = d.groupby("seed")[["pred", "y"]].apply(lambda g: rmse(g["pred"], g["y"]))
    return dict(rmse_mean=per_seed.mean(), rmse_std=per_seed.std(ddof=0),
                rmse_min=per_seed.min(), rmse_max=per_seed.max(),
                rmse_sbj_pooled=rmse(d.loc[d.is_sbj, "pred"], d.loc[d.is_sbj, "y"]),
                rmse_nonsbj_pooled=rmse(d.loc[~d.is_sbj, "pred"], d.loc[~d.is_sbj, "y"]),
                rmse_pooled=rmse(d["pred"], d["y"]))


if __name__ == "__main__":
    os.makedirs(os.path.dirname(ARGS.out) or ".", exist_ok=True)
    t0 = time.time()
    seeds = SEEDS[:ARGS.n_seeds]
    print(f"{n} events, {n_sta} stations, {len(MODELS)} models, {N_WORKERS} workers, "
          f"{len(seeds)} seeds; C12={ARGS.c12} C6={ARGS.c6} key={ARGS.key}")
    for k, Cm in C_MATS.items():
        off = ~np.eye(n_sta, dtype=bool)
        print(f"  C[{k}] station matrix: max=1, median row sum={np.median(Cm.sum(1)):.4f}, "
              f"frac exact zero (offdiag)={np.mean(Cm[off] == 0):.3f}, frac < 1e-6={np.mean(Cm[off] < 1e-6):.3f}, "
              f"asymmetry median |C-C^T|/max over connected={np.median((np.abs(Cm-Cm.T)/np.maximum(np.maximum(Cm,Cm.T),1e-300))[off & ((Cm>0)|(Cm.T>0))]):.2f}")
    all_stations = sorted(df["station_key"].unique())

    with mp.Pool(N_WORKERS) as pool:
        full = {}
        for name, p, nl in pool.imap_unordered(task_full, [m["name"] for m in MODELS]):
            full[name] = dict(params=p, nll=nl)
            print(f"  full fit {name:17s} NLL={nl:9.3f}  " + "  ".join(f"{k}={v:.4g}" for k, v in p.items()), flush=True)
        loso_async = pool.map_async(task_loso, [(m["name"], full[m["name"]]["params"]) for m in MODELS])
        tasks = [(m["name"], s, full[m["name"]]["params"], all_stations) for m in MODELS for s in seeds]
        split_rows = []
        for i, rows in enumerate(pool.imap_unordered(task_split, tasks), 1):
            split_rows.extend(rows)
            if i % 25 == 0:
                print(f"  splits {i}/{len(tasks)}  {(time.time()-t0)/60:.1f} min", flush=True)
        loso = dict(loso_async.get())

    nll_dist = full["dist"]["nll"]
    full_rows = []
    for m in MODELS:
        f = full[m["name"]]
        row = dict(model=m["name"], nll=f["nll"], delta_nll_vs_dist=nll_dist - f["nll"],
                   **{f"hp_{k}": v for k, v in f["params"].items()})
        if m["trans"]:
            row["eff_trans_var_s2t_a2"] = f["params"]["s2_t"] * f["params"]["a"] ** 2
            row.update(far_pair_shares(m, f["params"]))
        if m["dist"]:
            row["spatial_frac_dist"] = f["params"]["s2_d"] / (f["params"]["s2_d"] + f["params"]["nugget"])
        pr = loso[m["name"]]
        row.update(loso_rmse=rmse(pr, y), loso_rmse_sbj=rmse(pr[sbj], y[sbj]),
                   loso_rmse_nonsbj=rmse(pr[~sbj], y[~sbj]))
        full_rows.append(row)
    full_df = pd.DataFrame(full_rows)
    full_df.to_csv(f"{ARGS.out}_full_fit_and_loso.csv", index=False)

    sp = pd.DataFrame(split_rows)
    sp.to_csv(f"{ARGS.out}_split_predictions.csv", index=False)
    summ = pd.DataFrame([dict(model=m["name"], fit=fn, **summarize_preds(sp[(sp.model == m["name"]) & (sp.fit == fn)]))
                         for m in MODELS for fn in ("train", "trainval")])
    summ.to_csv(f"{ARGS.out}_split_summary.csv", index=False)
    hp_cols = [c for c in sp.columns if c.startswith("hp_")]
    hp_med = sp[sp.fit == "trainval"].dropna(subset=["fit_nll"]).groupby("model")[hp_cols].median()
    hp_med.to_csv(f"{ARGS.out}_split_hyperparams_median_trainval.csv")

    # pass/fail rule
    ref = summ[(summ.model == "dist") & (summ.fit == "trainval")].iloc[0]
    verdict_rows = []
    for m in MODELS:
        if not (m["dist"] and m["trans"]):
            continue
        r = summ[(summ.model == m["name"]) & (summ.fit == "trainval")].iloc[0]
        dn = nll_dist - full[m["name"]]["nll"]
        c1, c2, c3 = dn >= 2.0, r.rmse_mean <= ref.rmse_mean + 1e-12, r.rmse_sbj_pooled <= ref.rmse_sbj_pooled + 1e-12
        verdict_rows.append(dict(model=m["name"], delta_nll_vs_dist=dn, cond_dnll_ge_2=c1,
                                 split_trainval_rmse=r.rmse_mean, dist_split_trainval_rmse=ref.rmse_mean, cond_overall=c2,
                                 split_trainval_sbj=r.rmse_sbj_pooled, dist_split_trainval_sbj=ref.rmse_sbj_pooled, cond_sbj=c3,
                                 PASS=bool(c1 and c2 and c3)))
    verdict = pd.DataFrame(verdict_rows)
    verdict.to_csv(f"{ARGS.out}_pass_fail.csv", index=False)

    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40)
    print("\n=== FULL FIT + LOSO (station-level latent, integrated C) ===")
    print(full_df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("\n=== 20 SPLITS ===")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n=== median hyperparameters, train+val fits ===")
    print(hp_med.to_string(float_format=lambda v: f"{v:.4g}"))
    print("\n=== PASS/FAIL (dNLL>=2 AND trainval RMSE <= dist overall AND on SBJ) ===")
    print(verdict.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {ARGS.out}_*.csv; total {(time.time()-t0)/60:.1f} min")
