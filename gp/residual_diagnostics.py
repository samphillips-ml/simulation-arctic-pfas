# gp/residual_diagnostics.py
# Residual diagnostics for validation/obs_vs_sim_residuals.csv:
#   histogram + QQ plot, skew/kurtosis, pile-up check (detection-limit
#   values), station count, empirical variogram (chordal distance) with and
#   without SBJ stations, residual vs river distance.
# Run from repo root: .pfas-sim/bin/python gp/residual_diagnostics.py

import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, "gp")
from gp_common import load_residuals, chordal_km, SBJ_IDS, RESIDUAL_COL

FIG_DIR = "gp/figures"
BIN_EDGES_KM = [0, 1e-6, 100, 200, 300, 500, 750, 1000, 1500, 2000,
                2500, 3000, 4000, 6000]

df = load_residuals()
r = df[RESIDUAL_COL].values.astype(float)
n = len(r)

# ---------------- distribution ----------------
print("\n=== Residual distribution ===")
print(f"n={n}  mean={r.mean():.4f}  median={np.median(r):.4f}  "
      f"std={r.std(ddof=1):.4f}  min={r.min():.4f}  max={r.max():.4f}")
print(f"skew={stats.skew(r):.3f}  excess kurtosis (Fisher)={stats.kurtosis(r):.3f}  "
      f"kurtosis (Pearson)={stats.kurtosis(r, fisher=False):.3f}")
sw = stats.shapiro(r)
print(f"Shapiro-Wilk W={sw.statistic:.4f} p={sw.pvalue:.2e}")

fig, ax = plt.subplots(figsize=(6, 4))
ax.hist(r, bins=40, color="steelblue", edgecolor="white")
ax.set_xlabel("residual = obs - sim (ng/L)")
ax.set_ylabel("count")
ax.set_title(f"PFOA residuals (n={n}), skew={stats.skew(r):.2f}, "
             f"excess kurt={stats.kurtosis(r):.2f}")
fig.savefig(f"{FIG_DIR}/residual_hist.png", dpi=150, bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(5, 5))
(osm, osr), (slope, intercept, rr) = stats.probplot(r, dist="norm")
ax.scatter(osm, osr, s=12, color="steelblue")
ax.plot(osm, slope * osm + intercept, color="firebrick", lw=1)
ax.set_xlabel("theoretical normal quantiles")
ax.set_ylabel("residual quantiles (ng/L)")
ax.set_title(f"QQ plot, r={rr:.3f}")
fig.savefig(f"{FIG_DIR}/residual_qq.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------------- pile-up / detection limit ----------------
print("\n=== Pile-up check: most frequent observed concentrations ===")
obs = df["PFAS_concentration_ngL"].astype(float)
vc = obs.value_counts().head(8)
for v, c in vc.items():
    print(f"  obs={v:<8g} count={c:3d} ({100*c/n:4.1f}%)")
print("\n--- most frequent residual values (rounded to 1e-4) ---")
vr = pd.Series(np.round(r, 4)).value_counts().head(5)
for v, c in vr.items():
    print(f"  residual={v:<9g} count={c:3d} ({100*c/n:4.1f}%)")
print("\n--- per source: minimum observed value and how many rows sit at it ---")
g = df.groupby("source_doi")["PFAS_concentration_ngL"]
tab = pd.DataFrame({"n": g.size(), "min_obs": g.min(),
                    "n_at_min": g.apply(lambda s: int((s == s.min()).sum()))})
tab["frac_at_min"] = tab["n_at_min"] / tab["n"]
print(tab.sort_values("n", ascending=False).to_string())
below = df[obs <= 0.01]
print(f"\nrows with obs <= 0.01 ng/L: {len(below)}")

# ---------------- stations ----------------
print("\n=== Stations ===")
n_sta = df["station_key"].nunique()
print(f"unique stations by rounded lat/lon (4 dp): {n_sta}  "
      f"(expected 123) -> {'OK' if n_sta == 123 else 'MISMATCH'}")
ev_per = df.groupby("station_id").size()
print(f"events per station: min={ev_per.min()} median={ev_per.median():.0f} "
      f"max={ev_per.max()}; stations with >1 event: {(ev_per > 1).sum()}")
sbj_mask = df["is_sbj"].values
print(f"SBJ stations present: {df.loc[sbj_mask, 'station_id'].nunique()} of "
      f"{len(SBJ_IDS)} labeled; SBJ events: {sbj_mask.sum()}; "
      f"29 and 32 in SBJ_IDS: {29 in SBJ_IDS and 32 in SBJ_IDS}")

# ---------------- empirical variogram ----------------
D = chordal_km(df["lat"].values, df["lon"].values)   # event-by-event, km
iu = np.triu_indices(n, k=1)


def variogram(mask, label):
    idx = np.where(mask)[0]
    sub_iu = np.triu_indices(len(idx), k=1)
    d = D[np.ix_(idx, idx)][sub_iu]
    gam = 0.5 * (r[idx][:, None] - r[idx][None, :])[sub_iu] ** 2
    edges = np.array(BIN_EDGES_KM)
    which = np.digitize(d, edges) - 1
    rows = []
    for b in range(len(edges) - 1):
        m = which == b
        if m.sum() == 0:
            continue
        rows.append((edges[b], edges[b + 1], d[m].mean(), gam[m].mean(),
                     int(m.sum())))
    out = pd.DataFrame(rows, columns=["lo_km", "hi_km", "mean_d_km",
                                      "semivariance", "n_pairs"])
    print(f"\n--- empirical variogram: {label} (n events={len(idx)}, "
          f"sample variance={r[idx].var(ddof=1):.4f}) ---")
    print(out.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    return out, r[idx].var(ddof=1)


v_all, var_all = variogram(np.ones(n, bool), "all stations")
v_nosbj, var_nosbj = variogram(~sbj_mask, "excluding SBJ stations")

fig, ax = plt.subplots(figsize=(7, 4.5))
for v, var, lab, col in [(v_all, var_all, "all stations", "steelblue"),
                         (v_nosbj, var_nosbj, "excluding SBJ", "darkorange")]:
    co = v[v["hi_km"] <= 1e-6]
    rest = v[v["hi_km"] > 1e-6]
    ax.plot(rest["mean_d_km"], rest["semivariance"], "o-", color=col, label=lab)
    if len(co):
        ax.plot([0], co["semivariance"], "s", color=col, mfc="none",
                label=f"{lab}: co-located pairs")
    ax.axhline(var, color=col, ls=":", lw=1)
    for _, row in rest.iterrows():
        ax.annotate(str(row["n_pairs"]), (row["mean_d_km"], row["semivariance"]),
                    textcoords="offset points", xytext=(0, 5), fontsize=6,
                    ha="center", color=col)
ax.set_xlabel("chordal distance between stations (km)")
ax.set_ylabel("semivariance 0.5 E[(r_i - r_j)^2]  (ng/L)^2")
ax.set_title("Empirical variogram of residuals (dotted = sample variance)")
ax.legend(fontsize=8)
fig.savefig(f"{FIG_DIR}/variogram_all_vs_noSBJ.png", dpi=150, bbox_inches="tight")
plt.close(fig)

# ---------------- residual vs river distance ----------------
print("\n=== Residual vs river_dist_km ===")
rd = df["river_dist_km"].values.astype(float)
rho, p = stats.spearmanr(rd, r)
pr, pp = stats.pearsonr(rd, r)
print(f"spearman rho={rho:.3f} (p={p:.2e}); pearson r={pr:.3f} (p={pp:.2e})")
rho_ns, p_ns = stats.spearmanr(rd[~sbj_mask], r[~sbj_mask])
print(f"excluding SBJ: spearman rho={rho_ns:.3f} (p={p_ns:.2e})")
fig, ax = plt.subplots(figsize=(6.5, 4.5))
ax.scatter(rd[~sbj_mask], r[~sbj_mask], s=14, alpha=0.7, label="non-SBJ",
           color="steelblue")
ax.scatter(rd[sbj_mask], r[sbj_mask], s=14, alpha=0.8, label="SBJ",
           color="darkorange")
ax.axhline(0, color="k", lw=0.5)
ax.set_xlabel("distance to nearest river source (km)")
ax.set_ylabel("residual = obs - sim (ng/L)")
ax.set_title(f"Residual vs river distance (spearman rho={rho:.2f})")
ax.legend()
fig.savefig(f"{FIG_DIR}/residual_vs_river_dist.png", dpi=150, bbox_inches="tight")
plt.close(fig)

print(f"\nFigures saved to {FIG_DIR}/: residual_hist.png, residual_qq.png, "
      f"variogram_all_vs_noSBJ.png, residual_vs_river_dist.png")
