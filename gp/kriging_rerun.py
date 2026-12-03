# gp/kriging_rerun.py
# Fair kriging row. The existing baselines (gnn/train_kriging_baseline*.py,
# gnn/run_full_ablation_multiseed.py) call pykrige OrdinaryKriging(lon, lat,
# ...) with the default coordinates_type="euclidean", i.e. they krige in raw
# degrees. This reruns ordinary kriging on the same 20 station splits in
#   (a) raw lon/lat degrees (reproduces the original setup), and
#   (b) North Polar Stereographic coordinates in km (pyproj, sphere R=6371 km),
# with the original protocol: variogram model chosen on val from
# {spherical, exponential, gaussian} after fitting on train; then test
# predictions from the train-only model and from a train+val refit.
# Also LOSO (123 folds) for each coordinate system and variogram model.
# Run from repo root: .pfas-sim/bin/python gp/kriging_rerun.py

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
import sys
import time
import warnings
import numpy as np
import pandas as pd
import multiprocessing as mp
from pyproj import Transformer
from pykrige.ok import OrdinaryKriging

sys.path.insert(0, "gp")
from gp_common import load_residuals, station_split, SEEDS, RESIDUAL_COL

warnings.filterwarnings("ignore")
OUT_DIR = "gp/results"
VARIOGRAM_MODELS = ["spherical", "exponential", "gaussian"]
N_WORKERS = max(1, min(int(os.environ.get("SLURM_CPUS_ON_NODE", os.cpu_count() or 4)), 16))

df = load_residuals(verbose=False)
y = df[RESIDUAL_COL].values.astype(float)
n = len(y)
sid = df["station_id"].values
sbj = df["is_sbj"].values
lon = df["lon"].values.astype(float)
lat = df["lat"].values.astype(float)
_tf = Transformer.from_crs("EPSG:4326",
                           "+proj=stere +lat_0=90 +lat_ts=90 +lon_0=0 +R=6371000 +units=m",
                           always_xy=True)
_x, _y = _tf.transform(lon, lat)
COORDS = {"degrees": (lon, lat), "npstereo_km": (_x / 1000.0, _y / 1000.0)}


def krige(cs, tr, te, vmodel):
    X, Y = COORDS[cs]
    ok = OrdinaryKriging(X[tr], Y[tr], y[tr], variogram_model=vmodel,
                         verbose=False, enable_plotting=False)
    pred, _ = ok.execute("points", X[te], Y[te])
    return np.asarray(pred, dtype=float)


def rmse(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(np.sqrt(np.mean((a - b) ** 2))) if len(a) else np.nan


def task_split(args):
    cs, seed, all_stations = args
    tr_s, va_s, te_s = station_split(all_stations, seed)
    tr = np.where(df["station_key"].isin(tr_s).values)[0]
    va = np.where(df["station_key"].isin(va_s).values)[0]
    te = np.where(df["station_key"].isin(te_s).values)[0]
    trva = np.sort(np.concatenate([tr, va]))
    best, best_v = None, np.inf
    for vm in VARIOGRAM_MODELS:
        try:
            v = rmse(krige(cs, tr, va, vm), y[va])
        except Exception:
            continue
        if v < best_v:
            best, best_v = vm, v
    rows = []
    if best is None:
        return rows
    for fit_name, fidx in (("train", tr), ("trainval", trva)):
        try:
            pred = krige(cs, fidx, te, best)
        except Exception:
            continue
        for e, pr in zip(te, pred):
            rows.append(dict(coords=cs, seed=seed, fit=fit_name, variogram=best,
                             event=int(e), station_id=int(sid[e]),
                             is_sbj=bool(sbj[e]), y=y[e], pred=pr))
    return rows


def task_loso(args):
    cs, vm = args
    pred = np.full(n, np.nan)
    for s in np.unique(sid):
        te = np.where(sid == s)[0]
        tr = np.where(sid != s)[0]
        try:
            pred[te] = krige(cs, tr, te, vm)
        except Exception:
            pass
    return cs, vm, pred


def summarize(d):
    per_seed = d.groupby("seed")[["pred", "y"]].apply(lambda g: rmse(g["pred"], g["y"]))
    return dict(rmse_mean=per_seed.mean(), rmse_std=per_seed.std(ddof=0),
                rmse_min=per_seed.min(), rmse_max=per_seed.max(), n_seeds=len(per_seed),
                rmse_sbj_pooled=rmse(d.loc[d.is_sbj, "pred"], d.loc[d.is_sbj, "y"]),
                rmse_nonsbj_pooled=rmse(d.loc[~d.is_sbj, "pred"], d.loc[~d.is_sbj, "y"]),
                rmse_pooled=rmse(d["pred"], d["y"]))


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    t0 = time.time()
    all_stations = sorted(df["station_key"].unique())
    print(f"{n} events, {len(all_stations)} stations; coordinate systems: {list(COORDS)}")
    print(f"npstereo extent: x {COORDS['npstereo_km'][0].min():.0f}..{COORDS['npstereo_km'][0].max():.0f} km, "
          f"y {COORDS['npstereo_km'][1].min():.0f}..{COORDS['npstereo_km'][1].max():.0f} km")
    with mp.Pool(N_WORKERS) as pool:
        loso_async = pool.map_async(task_loso, [(cs, vm) for cs in COORDS for vm in VARIOGRAM_MODELS])
        rows = []
        for r in pool.imap_unordered(task_split, [(cs, s, all_stations) for cs in COORDS for s in SEEDS]):
            rows.extend(r)
        loso = loso_async.get()
    sp = pd.DataFrame(rows)
    sp.to_csv(f"{OUT_DIR}/kriging_split_predictions.csv", index=False)
    summ = []
    for cs in COORDS:
        for fit_name in ("train", "trainval"):
            d = sp[(sp.coords == cs) & (sp.fit == fit_name)]
            vc = d.drop_duplicates("seed")["variogram"].value_counts().to_dict()
            summ.append(dict(coords=cs, fit=fit_name, **summarize(d), variogram_choices=str(vc)))
    summ = pd.DataFrame(summ)
    summ.to_csv(f"{OUT_DIR}/kriging_split_summary.csv", index=False)
    lrows = []
    for cs, vm, pred in loso:
        ok = ~np.isnan(pred)
        lrows.append(dict(coords=cs, variogram=vm, n_pred=int(ok.sum()),
                          loso_rmse=rmse(pred[ok], y[ok]),
                          loso_rmse_sbj=rmse(pred[ok & sbj], y[ok & sbj]),
                          loso_rmse_nonsbj=rmse(pred[ok & ~sbj], y[ok & ~sbj])))
    lo = pd.DataFrame(lrows)
    lo.to_csv(f"{OUT_DIR}/kriging_loso.csv", index=False)
    pd.set_option("display.width", 250)
    print("\n=== kriging, 20 splits (per-seed mean +/- std; SBJ/non-SBJ pooled) ===")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n=== kriging LOSO by coordinate system and variogram model ===")
    print(lo.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print(f"\nwrote {OUT_DIR}/kriging_split_predictions.csv, kriging_split_summary.csv, kriging_loso.csv; "
          f"{(time.time()-t0)/60:.1f} min")
