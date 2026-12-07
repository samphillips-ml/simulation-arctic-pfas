# gp/poster_figures.py
# Poster figures (PNG 300 dpi + PDF) in gp/figures/poster/, cartopy NorthPolarStereo.
#   a  distance-GP posterior mean and SD of the residual on a regular grid, stations overplotted
#   b  bar chart of test RMSE (20 splits, train+val): all / SBJ / non-SBJ per model
#   c  residual variogram, all stations vs excluding SBJ
#   d  Mackenzie outflow zoom of simulated PFOA with stations 29 and 32 and their residuals
#   e  (only if the integrated ladder passed) posterior mean for the best transport kernel,
#      using the full exposure fields for grid-to-station covariance
# Run from repo root: .pfas-sim/bin/python gp/poster_figures.py --figs a c d   (then b e)

import os
os.environ.setdefault("OMP_NUM_THREADS", "4")
import sys
import glob
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.path as mpath
from matplotlib.colors import TwoSlopeNorm, Normalize
import cartopy
cartopy.config["data_dir"] = "/scratch/sphill86/.cache/cartopy"
import cartopy.crs as ccrs
import cartopy.feature as cfeature
from scipy.linalg import cho_factor, cho_solve

sys.path.insert(0, "gp")
from gp_common import load_residuals, chordal_km, RESIDUAL_COL, SBJ_IDS

OUT = "gp/figures/poster"
R = "gp/results"
FINAL_NC = "output/FINAL_simulation_pfoa-20_06_2026.nc"
INT_DIR = "/scratch/sphill86/pfas_connectivity_integrated"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 13, "savefig.bbox": "tight",
                     "pdf.fonttype": 42})

df = load_residuals(verbose=False)
y = df[RESIDUAL_COL].values.astype(float)
n = len(y)
elat, elon = df["lat"].values, df["lon"].values
sid = df["station_id"].values
sbj = df["is_sbj"].values


def save(fig, name):
    fig.savefig(f"{OUT}/{name}.png", dpi=300)
    fig.savefig(f"{OUT}/{name}.pdf")
    plt.close(fig)
    print(f"saved {OUT}/{name}.png and .pdf")


def polar_axes(fig, pos, lat_min=60.0, central_longitude=-45.0):
    ax = fig.add_subplot(*pos, projection=ccrs.NorthPolarStereo(central_longitude=central_longitude))
    ax.set_extent([-180, 180, lat_min, 90], ccrs.PlateCarree())
    theta = np.linspace(0, 2 * np.pi, 400)
    verts = np.vstack([np.sin(theta), np.cos(theta)]).T * 0.5 + 0.5
    ax.set_boundary(mpath.Path(verts), transform=ax.transAxes)
    ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="0.86", edgecolor="none", zorder=3)
    ax.coastlines("50m", lw=0.4, color="0.3", zorder=4)
    ax.gridlines(lw=0.3, color="0.5", alpha=0.6, zorder=5,
                 xlocs=np.arange(-180, 180, 45), ylocs=[60, 70, 80])
    return ax


def dist_hyperparams():
    ff = pd.read_csv(f"{R}/ladder_full_fit_and_loso.csv").set_index("model").loc["dist"]
    return dict(s2=ff.hp_s2_d, ell=ff.hp_ell_km, c=ff.hp_c, nug=ff.hp_nugget)


def regular_grid(dlat=0.5, dlon=1.0, lat_min=60.0):
    lat_e = np.arange(lat_min, 90 + 1e-9, dlat)
    lon_e = np.arange(-180, 180 + 1e-9, dlon)
    lat_c = 0.5 * (lat_e[:-1] + lat_e[1:])
    lon_c = 0.5 * (lon_e[:-1] + lon_e[1:])
    LA, LO = np.meshgrid(lat_c, lon_c, indexing="ij")
    return lat_e, lon_e, LA, LO


def fig_a():
    hp = dist_hyperparams()
    D = chordal_km(elat, elon)
    K = hp["s2"] * np.exp(-D / hp["ell"]) + hp["c"]
    K[np.diag_indices(n)] += hp["nug"] + 1e-10
    cf = cho_factor(K, lower=True)
    alpha = cho_solve(cf, y)
    lat_e, lon_e, LA, LO = regular_grid()
    Dg = chordal_km(LA.ravel(), LO.ravel(), elat, elon)
    Ks = hp["s2"] * np.exp(-Dg / hp["ell"]) + hp["c"]
    mean = (Ks @ alpha).reshape(LA.shape)
    V = cho_solve(cf, Ks.T)
    var = hp["s2"] + hp["c"] - np.einsum("ij,ji->i", Ks, V)
    sd = np.sqrt(np.maximum(var, 0)).reshape(LA.shape)

    fig = plt.figure(figsize=(13, 6.4))
    lim = 0.12
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
    ax = polar_axes(fig, (1, 2, 1))
    pm = ax.pcolormesh(lon_e, lat_e, mean, cmap="RdBu_r", norm=norm, transform=ccrs.PlateCarree(),
                       zorder=1, shading="flat")
    ax.scatter(elon, elat, c=y, cmap="RdBu_r", norm=norm, s=28, edgecolor="k", lw=0.5,
               transform=ccrs.PlateCarree(), zorder=6)
    cb = fig.colorbar(pm, ax=ax, orientation="horizontal", pad=0.03, fraction=0.045, extend="both")
    cb.set_label("posterior mean residual, obs − sim (ng/L)")
    ax.set_title(f"Distance GP: posterior mean\n(ℓ = {hp['ell']:.0f} km, points = observed residuals)")

    ax2 = polar_axes(fig, (1, 2, 2))
    pm2 = ax2.pcolormesh(lon_e, lat_e, sd, cmap="viridis", transform=ccrs.PlateCarree(), zorder=1,
                         shading="flat", vmin=0, vmax=np.sqrt(hp["s2"] + hp["c"]))
    ax2.scatter(elon, elat, s=12, c="w", edgecolor="k", lw=0.5, transform=ccrs.PlateCarree(), zorder=6)
    cb2 = fig.colorbar(pm2, ax=ax2, orientation="horizontal", pad=0.03, fraction=0.045)
    cb2.set_label("posterior SD (ng/L)")
    ax2.set_title("Distance GP: posterior SD\n(prior SD = %.3f ng/L)" % np.sqrt(hp["s2"] + hp["c"]))
    save(fig, "a_distance_gp_posterior")


def fig_c():
    r = y
    D = chordal_km(elat, elon)
    edges = np.array([0, 1e-6, 100, 200, 300, 500, 750, 1000, 1500, 2000, 2500, 3000, 4000, 6000])

    def vario(mask):
        idx = np.where(mask)[0]
        iu = np.triu_indices(len(idx), k=1)
        d = D[np.ix_(idx, idx)][iu]
        g = 0.5 * (r[idx][:, None] - r[idx][None, :])[iu] ** 2
        b = np.digitize(d, edges) - 1
        rows = [(d[b == k].mean() if k > 0 else 0.0, g[b == k].mean(), (b == k).sum())
                for k in range(len(edges) - 1) if (b == k).sum() > 0]
        return np.array(rows), r[idx].var(ddof=1)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for mask, lab, col in [(np.ones(n, bool), "all 123 stations (177 events)", "#1f77b4"),
                           (~sbj, "excluding 26 SBJ / Mackenzie-area stations (128 events)", "#ff7f0e")]:
        v, var = vario(mask)
        co, rest = v[0], v[1:]
        ax.plot(rest[:, 0], rest[:, 1], "o-", color=col, lw=1.8, ms=5, label=lab)
        ax.plot([0], [co[1]], "s", color=col, mfc="none", ms=7)
        ax.axhline(var, color=col, ls=":", lw=1.2)
    ax.plot([], [], "s", color="0.4", mfc="none", label="co-located pairs (same station)")
    ax.plot([], [], ":", color="0.4", label="sample variance")
    ax.set_xlabel("chordal distance between stations (km)")
    ax.set_ylabel("semivariance  ½·E[(rᵢ − rⱼ)²]   (ng/L)²")
    ax.set_title("Empirical variogram of PFOA residuals (obs − sim)")
    ax.set_xlim(-80, 4700)
    ax.set_ylim(0, None)
    ax.legend(fontsize=9, loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "c_residual_variogram")


def fig_d(t_index=18):
    import netCDF4
    f = netCDF4.Dataset(FINAL_NC)
    lat = f.variables["lat"][:]
    lon = f.variables["lon"][:]
    i = np.where((lat >= 64.0) & (lat <= 79.0))[0]
    j = np.where((lon >= -168) & (lon <= -100))[0]
    C = np.array(f.variables["C_layer1"][t_index][np.ix_(i, j)], dtype=float)
    f.close()
    dlat, dlon = float(lat[1] - lat[0]), float(lon[1] - lon[0])
    lat_e = np.concatenate([lat[i] - dlat / 2, [lat[i][-1] + dlat / 2]])
    lon_e = np.concatenate([lon[j] - dlon / 2, [lon[j][-1] + dlon / 2]])
    yr, mo = 2004 + t_index // 12, t_index % 12 + 1

    fig = plt.figure(figsize=(8.5, 6.5))
    ax = fig.add_subplot(1, 1, 1, projection=ccrs.NorthPolarStereo(central_longitude=-134))
    ax.set_extent([-150, -118, 67.5, 74.5], ccrs.PlateCarree())
    pm = ax.pcolormesh(lon_e, lat_e, np.ma.masked_invalid(C), cmap="YlOrRd",
                       norm=Normalize(0, 0.35), transform=ccrs.PlateCarree(), zorder=1, shading="flat")
    try:
        ax.add_feature(cfeature.LAND.with_scale("10m"), facecolor="0.86", zorder=3)
        ax.coastlines("10m", lw=0.5, color="0.2", zorder=4)
        ax.add_feature(cfeature.RIVERS.with_scale("10m"), edgecolor="#4a90d9", lw=0.8, zorder=4)
    except Exception as e:
        print("10m Natural Earth unavailable, using 50m:", e)
        ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="0.86", zorder=3)
        ax.coastlines("50m", lw=0.5, zorder=4)
    gl = ax.gridlines(draw_labels=True, lw=0.3, color="0.5", alpha=0.6, zorder=5,
                      xlocs=np.arange(-150, -115, 5), ylocs=np.arange(66, 76, 2))
    gl.top_labels = False
    gl.right_labels = False
    inwin = (elat >= 67.5) & (elat <= 74.5) & (elon >= -150) & (elon <= -118)
    other = inwin & ~np.isin(sid, [29, 32])
    ax.scatter(elon[other], elat[other], s=22, c="w", edgecolor="k", lw=0.6,
               transform=ccrs.PlateCarree(), zorder=6, label="other stations")
    offs = {29: (-60, 48), 32: (70, 105)}
    for s in (29, 32):
        e = np.where(sid == s)[0][0]
        ax.scatter(elon[e], elat[e], s=160, marker="*", c="k", edgecolor="w", lw=0.8,
                   transform=ccrs.PlateCarree(), zorder=7)
        txt = (f"station {s}\nobs {df.loc[e, 'PFAS_concentration_ngL']:.3f}, "
               f"sim {df.loc[e, 'sim_concentration']:.3f}\nresidual {y[e]:+.3f} ng/L")
        ax.annotate(txt, xy=ax.projection.transform_point(elon[e], elat[e], ccrs.PlateCarree()),
                    xytext=offs[s], textcoords="offset points", fontsize=9, zorder=8,
                    bbox=dict(boxstyle="round,pad=0.3", fc="w", ec="0.3", alpha=0.95),
                    arrowprops=dict(arrowstyle="-", color="0.3", lw=0.8))
    cb = fig.colorbar(pm, ax=ax, orientation="vertical", pad=0.02, fraction=0.04, extend="max")
    cb.set_label("simulated PFOA, layer 1 (0–200 m), ng/L")
    ax.set_title(f"Mackenzie outflow, simulated PFOA, {yr}-{mo:02d} (simulation month {t_index})\n"
                 f"stars: stations 29 and 32 (sampled {df.loc[np.where(sid == 29)[0][0], 'data']})")
    ax.legend(loc="lower left", fontsize=9, frameon=True)
    save(fig, "d_mackenzie_zoom")


def fig_b(best_transport=None):
    ls = pd.read_csv(f"{R}/ladder_split_summary.csv")
    ks = pd.read_csv(f"{R}/kriging_split_summary.csv")
    ex = pd.read_csv(f"{R}/existing_ablation_recovered_from_model_comparison.csv").set_index("model")

    def row_l(model):
        r = ls[(ls.model == model) & (ls.fit == "trainval")].iloc[0]
        return r.rmse_mean, r.rmse_std, r.rmse_sbj_pooled, r.rmse_nonsbj_pooled

    def row_k(cs):
        r = ks[(ks.coords == cs) & (ks.fit == "trainval")].iloc[0]
        return r.rmse_mean, r.rmse_std, r.rmse_sbj_pooled, r.rmse_nonsbj_pooled

    def row_e(m):
        r = ex.loc[m]
        return r.rmse_mean, r.rmse_std, r.rmse_sbj_pooled, r.rmse_nonsbj_pooled

    entries = [("mean offset", row_l("iid")), ("kriging\n(lon/lat deg)", row_k("degrees")),
               ("GCN", row_e("gcn")), ("MLP", row_e("mlp")),
               ("kriging\n(polar stereo km)", row_k("npstereo_km")), ("distance GP", row_l("dist"))]
    if best_transport is not None:
        li = pd.read_csv(f"{R}/ladder_int_split_summary.csv")
        r = li[(li.model == best_transport) & (li.fit == "trainval")].iloc[0]
        entries.append((f"best transport\n({best_transport})", (r.rmse_mean, r.rmse_std, r.rmse_sbj_pooled, r.rmse_nonsbj_pooled)))
    labels = [e[0] for e in entries]
    vals = np.array([e[1] for e in entries])
    x = np.arange(len(entries))
    w = 0.27
    fig, ax = plt.subplots(figsize=(10.5, 5))
    ax.bar(x - w, vals[:, 0], w, yerr=vals[:, 1], capsize=3, color="#4c72b0", label="all test events (mean ± std over 20 splits)")
    ax.bar(x, vals[:, 2], w, color="#dd8452", label="SBJ / Mackenzie-area events (pooled)")
    ax.bar(x + w, vals[:, 3], w, color="#55a868", label="non-SBJ events (pooled)")
    for xi, v in zip(x, vals[:, 0]):
        ax.text(xi - w, v + vals[list(x).index(xi), 1] + 0.002, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("test RMSE of residual (ng/L)")
    ax.set_title("Bias-correction test RMSE, same 20 station-level splits (fit on train+val)")
    ax.legend(fontsize=9, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_ylim(0, max(vals[:, 2].max(), (vals[:, 0] + vals[:, 1]).max()) * 1.15)
    save(fig, "b_test_rmse_bars")


def fig_e(best_model):
    """Posterior mean for the best sum kernel, grid covariance from full exposure fields."""
    ff = pd.read_csv(f"{R}/ladder_int_full_fit_and_loso.csv").set_index("model").loc[best_model]
    horizon = 12 if "12" in best_model else 6
    key = f"exposure_{horizon}mo"
    z = np.load(f"{R}/exposure_{horizon}mo_mean.npz")
    Cs = z["exposure"].astype(float)
    np.fill_diagonal(Cs, 0.0)
    cmax = Cs.max()
    Cs /= cmax
    n_sta = Cs.shape[0]
    starts = sorted(glob.glob(f"{INT_DIR}/start_*"))
    # mean full field per source station, coarsened (lat x2, lon x8)
    import netCDF4
    fields = None
    for sdir in starts:
        for s in range(n_sta):
            zz = np.load(f"{sdir}/pulse_{s:03d}.npz")
            F = zz[key].astype(float)[::2, ::8]
            if fields is None:
                fields = np.zeros((n_sta,) + F.shape)
            fields[s] += F / len(starts)
    fields /= cmax
    f = netCDF4.Dataset(FINAL_NC)
    glat = f.variables["lat"][:][::2]
    glon = f.variables["lon"][:][::8]
    f.close()
    LA, LO = np.meshgrid(glat, glon, indexing="ij")
    G = LA.size
    a, s2t, s2d, ell, c = ff.hp_a, ff.hp_s2_t, ff.hp_s2_d, ff.hp_ell_km, ff.hp_c
    M = np.zeros((n, n_sta)); M[np.arange(n), sid] = 1.0
    B = np.eye(n_sta) + a * Cs
    T = s2t * (B.T @ B)
    D = chordal_km(elat, elon)
    K = s2d * np.exp(-D / ell) + c + M @ T @ M.T
    K[np.diag_indices(n)] += ff.hp_nugget + 1e-10
    alpha = cho_solve(cho_factor(K, lower=True), y)
    Cg = fields.reshape(n_sta, G).T                     # G x n_sta, source k -> grid g
    # cov(f_g, z_j) = s2t * (a*C_{j->g} + a^2 * sum_k C_{k->g} C_{k->j})
    cov_gs = s2t * (a * Cg + a * a * (Cg @ Cs))
    Dg = chordal_km(LA.ravel(), LO.ravel(), elat, elon)
    Ks = s2d * np.exp(-Dg / ell) + c + cov_gs @ M.T
    mean = (Ks @ alpha).reshape(LA.shape)
    fig = plt.figure(figsize=(6.8, 6.8))
    lim = 0.12
    norm = TwoSlopeNorm(vcenter=0.0, vmin=-lim, vmax=lim)
    ax = polar_axes(fig, (1, 1, 1))
    pm = ax.pcolormesh(glon, glat, mean, cmap="RdBu_r", norm=norm, transform=ccrs.PlateCarree(), zorder=1)
    ax.scatter(elon, elat, c=y, cmap="RdBu_r", norm=norm, s=28, edgecolor="k", lw=0.5,
               transform=ccrs.PlateCarree(), zorder=6)
    cb = fig.colorbar(pm, ax=ax, orientation="horizontal", pad=0.03, fraction=0.045, extend="both")
    cb.set_label("posterior mean residual (ng/L)")
    ax.set_title(f"{best_model}: posterior mean (full-field exposure covariance)")
    save(fig, "e_transport_gp_posterior")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--figs", nargs="+", default=["a", "c", "d"])
    ap.add_argument("--best-transport", default=None)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for f in args.figs:
        {"a": fig_a, "c": fig_c, "d": fig_d,
         "b": lambda: fig_b(args.best_transport),
         "e": lambda: fig_e(args.best_transport)}[f]()
