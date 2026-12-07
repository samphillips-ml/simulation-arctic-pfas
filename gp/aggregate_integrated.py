# gp/aggregate_integrated.py
# Averages the four seasonal exposure matrices from gp/compute_connectivity_integrated.py
# (starts 144/147/150/153 = Jan/Apr/Jul/Oct 2016) for the 6- and 12-month horizons,
# saves exposure_{6,12}mo_mean.npz to gp/results/ and to scratch, and reports sparsity
# next to the old snapshot matrices. Run from repo root.

import os
import numpy as np
import pandas as pd

INT_DIR = "/scratch/sphill86/pfas_connectivity_integrated"
STARTS = [144, 147, 150, 153]
R = "gp/results"
os.makedirs(R, exist_ok=True)


def sparsity(Cm, label):
    off = ~np.eye(Cm.shape[0], dtype=bool)
    v = Cm[off]
    vn = v / max(v.max(), 1e-300)
    return dict(matrix=label, max=v.max(), frac_exact_zero=np.mean(v == 0),
                frac_lt_1e6_normalized=np.mean(vn < 1e-6), frac_lt_1e3_normalized=np.mean(vn < 1e-3),
                median_row_sum_normalized=np.median((Cm / max(v.max(), 1e-300)).sum(1)))


rows, corr_rows = [], []
for m in (6, 12):
    mats, lat, lon, dist, nsteps = {}, None, None, None, None
    for s in STARTS:
        p = f"{INT_DIR}/start_{s}/exposure_{m}mo_start{s}.npz"
        z = np.load(p)
        mats[s] = z["exposure"].astype(float)
        lat, lon, dist, nsteps = z["lat"], z["lon"], z["dist"], int(z["nsteps"])
        rows.append(sparsity(mats[s], f"exposure_{m}mo_start{s}"))
    mean = np.mean([mats[s] for s in STARTS], axis=0)
    rows.append(sparsity(mean, f"exposure_{m}mo_MEAN"))
    old = np.load(f"validation/transport_connectivity_{m}mo.npz")["conn"]
    rows.append(sparsity(old, f"snapshot_{m}mo_old (start150)"))
    # pairwise agreement between starts, log10 of max-normalized exposure, off-diagonal
    off = ~np.eye(mean.shape[0], dtype=bool)
    L = {s: np.log10(mats[s][off] / mats[s].max() + 1e-10) for s in STARTS}
    for i, s1 in enumerate(STARTS):
        for s2 in STARTS[i + 1:]:
            corr_rows.append(dict(horizon=m, start_a=s1, start_b=s2, corr_log10=np.corrcoef(L[s1], L[s2])[0, 1],
                                  jaccard_nonzero=np.sum((mats[s1][off] > 0) & (mats[s2][off] > 0)) /
                                  max(np.sum((mats[s1][off] > 0) | (mats[s2][off] > 0)), 1)))
    out = dict(exposure=mean, dist=dist, lat=lat, lon=lon, starts=np.array(STARTS), nsteps=nsteps,
               **{f"exposure_start{s}": mats[s] for s in STARTS})
    np.savez(f"{R}/exposure_{m}mo_mean.npz", **out)
    np.savez(f"{INT_DIR}/exposure_{m}mo_mean.npz", **out)
    print(f"saved {R}/exposure_{m}mo_mean.npz and {INT_DIR}/exposure_{m}mo_mean.npz (sum over {nsteps} steps)")

sp = pd.DataFrame(rows)
cr = pd.DataFrame(corr_rows)
sp.to_csv(f"{R}/integrated_sparsity.csv", index=False)
cr.to_csv(f"{R}/integrated_start_agreement.csv", index=False)
pd.set_option("display.width", 200)
print("\n=== sparsity (off-diagonal) ===")
print(sp.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
print("\n=== agreement between start months ===")
print(cr.to_string(index=False, float_format=lambda v: f"{v:.3f}"))
