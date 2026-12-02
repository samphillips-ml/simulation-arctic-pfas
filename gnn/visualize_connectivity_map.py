# gnn/visualize_connectivity_map.py
# Overlays station-to-station transport connectivity on a polar map of the
# Arctic, so you can visually sanity-check whether connections follow known
# circulation features (Beaufort Gyre, Transpolar Drift, Fram Strait outflow)
# or look physically implausible (crossing land, no directional structure).
#
# Run from repo root: python gnn/visualize_connectivity_map.py
# Requires: pip install cartopy --break-system-packages  (if not already installed)

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
import cartopy.feature as cfeature

CONN_6MO = "validation/transport_connectivity_6mo.npz"
CONN_12MO = "validation/transport_connectivity_12mo.npz"
OUT_DIR = "validation/figures"

# How many of a station's strongest outgoing connections to draw
# (keeps plots readable -- with ~41 avg edges/node, drawing all of them
# for every station would be an unreadable mess)
TOP_K_DRAW = 8

# Specific stations to highlight individually (by index into the station
# list, 0-based) -- e.g. one you believe sits in the Beaufort Gyre, one
# near Fram Strait, one on the Siberian shelf. Fill these in once you know
# which indices correspond to which region, or leave empty to just plot
# the aggregate view first.
HIGHLIGHT_STATIONS = []  # e.g. [4, 51, 88] -- TODO fill in after first look


def load_conn(path):
    d = np.load(path)
    return d["conn"], d["lat"], d["lon"]


def plot_full_network(conn, lat, lon, horizon_label, out_path, top_k=TOP_K_DRAW):
    """Draw every station's top-K strongest outgoing connections as lines."""
    n = conn.shape[0]

    fig = plt.figure(figsize=(10, 10))
    ax = plt.axes(projection=ccrs.NorthPolarStereo())
    ax.set_extent([-180, 180, 60, 90], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor='lightgray', zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=2)
    ax.gridlines(draw_labels=False, linewidth=0.3, color='gray', alpha=0.5)

    # normalize edge weights for consistent line width/alpha scaling
    conn_nonzero = conn[conn > 1e-12]
    if len(conn_nonzero) == 0:
        print(f"WARNING: no nonzero connectivity values in {horizon_label}")
        return
    vmax = np.percentile(conn_nonzero, 99)  # robust to outliers

    for i in range(n):
        row = conn[i].copy()
        row[i] = 0  # exclude self
        if top_k < n - 1:
            top_idx = np.argpartition(row, -top_k)[-top_k:]
        else:
            top_idx = np.arange(n)
        for j in top_idx:
            w = conn[i, j]
            if w <= 1e-12:
                continue
            alpha = min(1.0, 0.15 + 0.65 * (w / vmax))
            lw = 0.4 + 1.6 * min(1.0, w / vmax)
            ax.plot(
                [lon[i], lon[j]], [lat[i], lat[j]],
                transform=ccrs.Geodetic(),
                color='steelblue', alpha=alpha, linewidth=lw, zorder=3,
            )

    ax.scatter(
        lon, lat, transform=ccrs.PlateCarree(),
        s=15, color='darkred', zorder=4, edgecolor='white', linewidth=0.3,
    )

    ax.set_title(
        f"Station-to-station transport connectivity ({horizon_label})\n"
        f"top-{top_k} strongest outgoing connections per station shown"
    )
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"saved {out_path}")


def plot_single_station(conn, lat, lon, station_idx, horizon_label, out_path):
    """Draw ALL outgoing connections from a single station, colored by
    strength, so you can inspect one location's connectivity pattern in
    detail (e.g. does it look like a contained gyre or an outflow?)."""
    n = conn.shape[0]
    row = conn[station_idx].copy()
    row[station_idx] = 0
    conn_nonzero = row[row > 1e-12]
    if len(conn_nonzero) == 0:
        print(f"WARNING: station {station_idx} has no nonzero connections "
              f"in {horizon_label}, skipping")
        return
    vmax = row.max()

    fig = plt.figure(figsize=(9, 9))
    ax = plt.axes(projection=ccrs.NorthPolarStereo())
    ax.set_extent([-180, 180, 60, 90], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.LAND, facecolor='lightgray', zorder=1)
    ax.add_feature(cfeature.COASTLINE, linewidth=0.5, zorder=2)
    ax.gridlines(draw_labels=False, linewidth=0.3, color='gray', alpha=0.5)

    sc = ax.scatter(
        lon, lat, transform=ccrs.PlateCarree(),
        c=row, cmap='viridis', s=40, zorder=3,
        edgecolor='white', linewidth=0.3, vmin=0, vmax=vmax,
    )
    ax.scatter(
        [lon[station_idx]], [lat[station_idx]], transform=ccrs.PlateCarree(),
        s=150, marker='*', color='red', zorder=4,
        edgecolor='black', linewidth=0.8, label='source station',
    )
    plt.colorbar(sc, ax=ax, shrink=0.7, label='connectivity (pulse mass received)')
    ax.legend(loc='lower left')
    ax.set_title(
        f"Connectivity FROM station {station_idx} ({horizon_label})\n"
        f"lat={lat[station_idx]:.2f}, lon={lon[station_idx]:.2f}"
    )
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"saved {out_path}")


if __name__ == '__main__':
    for horizon, path in [("6mo", CONN_6MO), ("12mo", CONN_12MO)]:
        conn, lat, lon = load_conn(path)
        plot_full_network(
            conn, lat, lon, horizon,
            f"{OUT_DIR}/connectivity_network_{horizon}.png",
        )

        for idx in HIGHLIGHT_STATIONS:
            plot_single_station(
                conn, lat, lon, idx, horizon,
                f"{OUT_DIR}/connectivity_from_station_{idx}_{horizon}.png",
            )

    if not HIGHLIGHT_STATIONS:
        print("\nHIGHLIGHT_STATIONS is empty -- only the full-network plots "
              "were made. Look at those first, pick a few station indices "
              "that sit in interesting regions (Beaufort, Fram Strait, "
              "Siberian shelf), fill in HIGHLIGHT_STATIONS, and re-run for "
              "detailed single-station views.")