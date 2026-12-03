# gp/gp_ladder.py
# Model ladder for the PFOA residuals, numpy/scipy only. Every model is a
# zero-mean (or river-distance linear-mean) GP with kernel built from:
#   distance  : s2_d * exp(-D / ell),  D = chordal distance (km)
#   transport : s2_t * (I + a*C)^T (I + a*C), C = station connectivity
#               (normalized by its max) mapped to events by station_id,
#               rows = source, cols = destination, diagonal 0
#   constant c and nugget*I
# Mean models use H = [1, standardized river_dist_km]; beta is profiled out
# by GLS inside the likelihood (joint ML of beta and kernel parameters), and
# the reported NLL is that profile NLL so all rows are on the same scale.
# Evaluation: full-data fit (NLL, hyperparameters); leave-one-station-out
# with hyperparameters fixed at the full fit (beta re-estimated per fold);
# the same 20 station splits as gnn/run_full_ablation_multiseed.py, fitting
# on train only and on train+val, predicting test.
# Run from repo root: .pfas-sim/bin/python gp/gp_ladder.py

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import time
import itertools
import numpy as np
import pandas as pd
import multiprocessing as mp
from scipy.linalg import cho_factor, cho_solve, solve
from scipy.optimize import minimize

sys.path.insert(0, "gp")
from gp_common import (load_residuals, chordal_km, station_split, SEEDS,
                       RESIDUAL_COL, CONN_6MO, CONN_12MO)

OUT_DIR = "gp/results"
JITTER = 1e-10
N_WORKERS = max(1, min(int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count() or 4)), 16))
N_STARTS_FULL = 16
N_STARTS_SPLIT = 5

# ---------------- data (module level so forked workers share it) ----------
df = load_residuals(verbose=False)
y = df[RESIDUAL_COL].values.astype(float)
n = len(y)
D = chordal_km(df["lat"].values, df["lon"].values)
sid = df["station_id"].values
sbj = df["is_sbj"].values
rd = df["river_dist_km"].values.astype(float)
RD_MU, RD_SD = rd.mean(), rd.std()
H = np.column_stack([np.ones(n), (rd - RD_MU) / RD_SD])
VAR_Y = y.var(ddof=1)


def event_transport(path, symmetric=False):
    Cs = np.load(path)["conn"].astype(float)
    np.fill_diagonal(Cs, 0.0)
    if symmetric:
        Cs = np.maximum(Cs, Cs.T)
    Cs = Cs / Cs.max()
    Ce = Cs[np.ix_(sid, sid)]
    np.fill_diagonal(Ce, 0.0)
    return Ce


C_MATS = {"12mo": event_transport(CONN_12MO),
          "12mo_sym": event_transport(CONN_12MO, symmetric=True),
          "6mo": event_transport(CONN_6MO)}
EYE = np.eye(n)

MODELS = [
    dict(name="iid",                dist=False, trans=None,       mean=False, nested=None),
    dict(name="dist",               dist=True,  trans=None,       mean=False, nested="iid"),
    dict(name="dist+river",         dist=True,  trans=None,       mean=True,  nested="dist"),
    dict(name="trans12",            dist=False, trans="12mo",     mean=False, nested="iid"),
    dict(name="trans12sym",         dist=False, trans="12mo_sym", mean=False, nested="iid"),
    dict(name="dist+trans12",       dist=True,  trans="12mo",     mean=False, nested="dist"),
    dict(name="dist+trans12+river", dist=True,  trans="12mo",     mean=True,  nested="dist+river"),
    dict(name="trans6",             dist=False, trans="6mo",      mean=False, nested="iid"),
    dict(name="dist+trans6",        dist=True,  trans="6mo",      mean=False, nested="dist"),
    dict(name="dist+trans6+river",  dist=True,  trans="6mo",      mean=True,  nested="dist+river"),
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


def kernel_full(m, p):
    K = np.full((n, n), p["c"])
    if m["dist"]:
        K += p["s2_d"] * np.exp(-D / p["ell_km"])
    if m["trans"]:
        B = EYE + p["a"] * C_MATS[m["trans"]]
        K += p["s2_t"] * (B.T @ B)
    K[np.diag_indices(n)] += p["nugget"] + JITTER
    return K


def nll_from_K(K, yv, Hm):
    cf = cho_factor(K, lower=True, check_finite=False)
    if Hm is None:
        beta = None
        quad = yv @ cho_solve(cf, yv, check_finite=False)
    else:
        KiH = cho_solve(cf, Hm, check_finite=False)
        Kiy = cho_solve(cf, yv, check_finite=False)
        beta = solve(Hm.T @ KiH, Hm.T @ Kiy, assume_a="pos")
        r = yv - Hm @ beta
        quad = r @ cho_solve(cf, r, check_finite=False)
    logdet = 2.0 * np.sum(np.log(np.diag(cf[0])))
    return 0.5 * quad + 0.5 * logdet + 0.5 * len(yv) * np.log(2 * np.pi), beta


def unpack(m, theta):
    return dict(zip(param_names(m), np.exp(theta)))


def nll(theta, m, idx):
    p = unpack(m, theta)
    K = kernel_full(m, p)[np.ix_(idx, idx)]
    try:
        return nll_from_K(K, y[idx], H[idx] if m["mean"] else None)[0]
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
        s0 = np.clip(s0, lo, hi)
        res = minimize(nll, s0, args=(m, idx), method="L-BFGS-B",
                       bounds=list(zip(lo, hi)))
        if best is None or res.fun < best.fun:
            best = res
    p = unpack(m, best.x)
    K = kernel_full(m, p)[np.ix_(idx, idx)]
    nl, beta = nll_from_K(K, y[idx], H[idx] if m["mean"] else None)
    return p, float(nl), beta


def predict(m, p, tr, te):
    K = kernel_full(m, p)
    cf = cho_factor(K[np.ix_(tr, tr)], lower=True, check_finite=False)
    if m["mean"]:
        _, beta = nll_from_K(K[np.ix_(tr, tr)], y[tr], H[tr])
        resid = y[tr] - H[tr] @ beta
        mu0 = H[te] @ beta
    else:
        resid, mu0 = y[tr], 0.0
    return mu0 + K[np.ix_(te, tr)] @ cho_solve(cf, resid, check_finite=False)


def rmse(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else np.nan


# ---------------- tasks ----------------
def task_full(name):
    m = MODEL_BY_NAME[name]
    idx = np.arange(n)
    p, nl, beta = fit(m, idx, N_STARTS_FULL)
    return name, p, nl, beta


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
        p, nl, _ = fit(m, fidx, N_STARTS_SPLIT, warm=warm, seed=seed)
        pred = predict(m, p, fidx, te)
        for e, pr in zip(te, pred):
            rows.append(dict(model=name, seed=seed, fit=fit_name, event=int(e),
                             station_id=int(sid[e]), is_sbj=bool(sbj[e]),
                             y=y[e], pred=pr))
        rows[-1].update({f"hp_{k}": v for k, v in p.items()})
        rows[-1]["fit_nll"] = nl
    return rows


def summarize_preds(d):
    """d: per-event predictions with columns seed, is_sbj, y, pred."""
    per_seed = d.groupby("seed")[["pred", "y"]].apply(lambda g: rmse(g["pred"], g["y"]))
    return dict(rmse_mean=per_seed.mean(), rmse_std=per_seed.std(ddof=0),
                rmse_min=per_seed.min(), rmse_max=per_seed.max(),
                rmse_sbj_pooled=rmse(d.loc[d.is_sbj, "pred"], d.loc[d.is_sbj, "y"]),
                rmse_nonsbj_pooled=rmse(d.loc[~d.is_sbj, "pred"], d.loc[~d.is_sbj, "y"]),
                rmse_pooled=rmse(d["pred"], d["y"]))


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    print(f"{n} events, {len(np.unique(sid))} stations, {len(MODELS)} models, "
          f"{N_WORKERS} workers")
    for k, Cm in C_MATS.items():
        print(f"  C[{k}]: event matrix {Cm.shape}, max={Cm.max():.3f}, "
              f"median row sum={np.median(Cm.sum(1)):.4f}, frac zero={np.mean(Cm == 0):.3f}")
    all_stations = sorted(df["station_key"].unique())

    with mp.Pool(N_WORKERS) as pool:
        # 1) full fits
        full = {}
        for name, p, nl, beta in pool.imap_unordered(task_full, [m["name"] for m in MODELS]):
            full[name] = dict(params=p, nll=nl, beta=beta)
            print(f"  full fit {name:20s} NLL={nl:9.3f}  " +
                  "  ".join(f"{k}={v:.4g}" for k, v in p.items()) +
                  (f"  beta={np.round(beta, 4)}" if beta is not None else ""), flush=True)
        print(f"full fits done in {(time.time()-t0)/60:.1f} min", flush=True)

        # 2) LOSO and 3) splits, in one pool pass
        loso_res = pool.map_async(task_loso, [(m["name"], full[m["name"]]["params"]) for m in MODELS])
        split_tasks = [(m["name"], s, full[m["name"]]["params"], all_stations)
                       for m in MODELS for s in SEEDS]
        split_rows = []
        for i, rows in enumerate(pool.imap_unordered(task_split, split_tasks), 1):
            split_rows.extend(rows)
            if i % 20 == 0:
                print(f"  splits {i}/{len(split_tasks)}  {(time.time()-t0)/60:.1f} min", flush=True)
        loso = dict(loso_res.get())

    # ---------------- tables ----------------
    full_rows = []
    for m in MODELS:
        f = full[m["name"]]
        row = dict(model=m["name"], nll=f["nll"], **{f"hp_{k}": v for k, v in f["params"].items()})
        if f["beta"] is not None:
            row["beta_intercept"] = f["beta"][0]
            row["beta_river_per_1000km"] = f["beta"][1] / RD_SD * 1000.0
        if m["dist"]:
            row["spatial_frac_dist"] = f["params"]["s2_d"] / (f["params"]["s2_d"] + f["params"]["nugget"])
        if m["nested"]:
            row["delta_nll_vs_nested"] = full[m["nested"]]["nll"] - f["nll"]
            row["nested"] = m["nested"]
        pr = loso[m["name"]]
        row.update(loso_rmse=rmse(pr, y), loso_rmse_sbj=rmse(pr[sbj], y[sbj]),
                   loso_rmse_nonsbj=rmse(pr[~sbj], y[~sbj]),
                   loso_mae=float(np.mean(np.abs(pr - y))))
        full_rows.append(row)
    full_df = pd.DataFrame(full_rows)
    full_df.to_csv(f"{OUT_DIR}/ladder_full_fit_and_loso.csv", index=False)
    pd.DataFrame({"model": [m["name"] for m in MODELS for _ in range(n)],
                  "event": list(range(n)) * len(MODELS),
                  "y": np.tile(y, len(MODELS)),
                  "pred": np.concatenate([loso[m["name"]] for m in MODELS])}
                 ).to_csv(f"{OUT_DIR}/ladder_loso_predictions.csv", index=False)

    sp = pd.DataFrame(split_rows)
    sp.to_csv(f"{OUT_DIR}/ladder_split_predictions.csv", index=False)
    summ_rows = []
    for m in MODELS:
        for fit_name in ("train", "trainval"):
            d = sp[(sp.model == m["name"]) & (sp.fit == fit_name)]
            summ_rows.append(dict(model=m["name"], fit=fit_name, **summarize_preds(d)))
    summ = pd.DataFrame(summ_rows)
    summ.to_csv(f"{OUT_DIR}/ladder_split_summary.csv", index=False)

    # hyperparameter stability across splits (train+val fits)
    hp = sp[sp.fit == "trainval"].dropna(subset=["fit_nll"]).groupby("model")
    hp_cols = [c for c in sp.columns if c.startswith("hp_")]
    hp_med = hp[hp_cols].median()
    hp_med.to_csv(f"{OUT_DIR}/ladder_split_hyperparams_median_trainval.csv")

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 40)
    print("\n=== FULL FIT + LOSO ===")
    show = ["model", "nll", "nested", "delta_nll_vs_nested", "hp_s2_d", "hp_ell_km",
            "hp_s2_t", "hp_a", "hp_c", "hp_nugget", "spatial_frac_dist",
            "beta_river_per_1000km", "loso_rmse", "loso_rmse_sbj", "loso_rmse_nonsbj"]
    print(full_df[[c for c in show if c in full_df]].to_string(index=False,
          float_format=lambda v: f"{v:.4g}"))
    print("\n=== 20 SPLITS: test RMSE (per-seed mean +/- std; SBJ/non-SBJ pooled over seeds) ===")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n=== median hyperparameters over the 20 train+val fits ===")
    print(hp_med.to_string(float_format=lambda v: f"{v:.4g}"))
    print(f"\nwrote {OUT_DIR}/ladder_full_fit_and_loso.csv, ladder_loso_predictions.csv, "
          f"ladder_split_predictions.csv, ladder_split_summary.csv, "
          f"ladder_split_hyperparams_median_trainval.csv")
    print(f"total {(time.time()-t0)/60:.1f} min")
