"""
compute_transport_connectivity.py
Computes transport connectivity matrix between unique observation stations.
"""

import sys
sys.path.insert(0, 'simulation')

import numpy as np
import pandas as pd
import netCDF4
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from math import radians, sin, cos, asin, sqrt

from grid_utils import load_grid
from advection import upwind_step
from simulate import _dz, layer_mean_velocity

TOPAZ_PATH = 'data/topaz4_arctic_velocity_2004_2025.nc'
CSV_PATH   = 'validation/obs_vs_sim_residuals.csv'
OUT_DIR    = 'validation/figures'

DT         = 3600.0
HORIZONS   = [6, 12]
START_STEP = 150


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    a = sin((lat2-lat1)/2)**2 + cos(lat1)*cos(lat2)*sin((lon2-lon1)/2)**2
    return 2*R*asin(sqrt(max(0.0, min(1.0, a))))


def latlon_to_grid_idx(lat, lon, grid):
    i = int(np.argmin(np.abs(grid['lat'] - lat)))
    j = int(np.argmin(np.abs(grid['lon'] - lon)))
    return i, j


def preload_velocities(topaz_ds, grid, start_step, n_months):
    lat_s = grid['lat_idx_min']
    lat_e = grid['lat_idx_max']
    dz    = _dz(grid['depth'])
    vx1_list, vy1_list = [], []
    for t in range(start_step, start_step + n_months):
        vxo = np.array(topaz_ds.variables['vxo'][t, :, lat_s:lat_e, :])
        vyo = np.array(topaz_ds.variables['vyo'][t, :, lat_s:lat_e, :])
        vx1, vy1 = layer_mean_velocity(vxo, vyo, grid['layer1_idxs'], dz)
        vx1_list.append(vx1)
        vy1_list.append(vy1)
        print(f'  Loaded velocity t={t}', flush=True)
    return vx1_list, vy1_list


STEPS_PER_MONTH = int(round((365.25 / 12.0 * 86400.0) / DT))  # 730 at DT=3600s

def run_pulse(source_i, source_j, vx_list, vy_list, grid, n_months):
    C = np.zeros((grid['nlat'], grid['nlon']), dtype=np.float64)
    C[source_i, source_j] = 1.0
    C[grid['land_mask']] = 0.0
    for t in range(n_months):
        for _ in range(STEPS_PER_MONTH):
            C = upwind_step(C, vx_list[t], vy_list[t],
                            grid['dx'], grid['dy'], grid['land_mask'], DT)
    return C


if __name__ == '__main__':
    print('Loading grid...')
    grid = load_grid(TOPAZ_PATH)

    df = pd.read_csv(CSV_PATH)
    stations = df[['lat', 'lon']].drop_duplicates().reset_index(drop=True)
    n = len(stations)
    print(f'{n} unique stations')

    station_idx = [
        latlon_to_grid_idx(row['lat'], row['lon'], grid)
        for _, row in stations.iterrows()
    ]

    dist_matrix = np.zeros((n, n))
    for a in range(n):
        for b in range(a+1, n):
            d = haversine_km(
                stations.loc[a, 'lat'], stations.loc[a, 'lon'],
                stations.loc[b, 'lat'], stations.loc[b, 'lon']
            )
            dist_matrix[a, b] = d
            dist_matrix[b, a] = d

    # Sanity check: run one pulse and verify mass conservation
    print('\nRunning mass conservation check...')
    topaz_ds = netCDF4.Dataset(TOPAZ_PATH, decode_times=False)
    dz = _dz(grid['depth'])
    vxo = np.array(topaz_ds.variables['vxo'][START_STEP, :, grid['lat_idx_min']:grid['lat_idx_max'], :])
    vyo = np.array(topaz_ds.variables['vyo'][START_STEP, :, grid['lat_idx_min']:grid['lat_idx_max'], :])
    vx1, vy1 = layer_mean_velocity(vxo, vyo, grid['layer1_idxs'], dz)
    C_test = np.zeros((grid['nlat'], grid['nlon']), dtype=np.float64)
    C_test[120, 1440] = 1.0
    C_test[grid['land_mask']] = 0.0
    mass_before = C_test.sum()
    C_test = upwind_step(C_test, vx1, vy1, grid['dx'], grid['dy'],
                         grid['land_mask'], DT)
    mass_after = C_test.sum()
    print(f'  Mass before: {mass_before:.6f}  after: {mass_after:.6f}  '
          f'ratio: {mass_after/mass_before:.4f}')
    if mass_after / mass_before > 1.01:
        print('  WARNING: mass amplification detected, check velocity units')
    else:
        print('  Mass conservation ok, proceeding')

    for horizon in HORIZONS:
        print(f'\n--- Horizon: {horizon} months ---')
        vx_list, vy_list = preload_velocities(
            topaz_ds, grid, START_STEP, horizon
        )

        conn = np.zeros((n, n), dtype=np.float64)
        for src in range(n):
            si, sj = station_idx[src]
            if src % 10 == 0:
                print(f'  Pulse {src+1}/{n}', flush=True)
            C_final = run_pulse(si, sj, vx_list, vy_list, grid, horizon)
            for dst in range(n):
                if dst == src:
                    continue
                di, dj = station_idx[dst]
                conn[src, dst] = C_final[di, dj]

        out_path = f'validation/transport_connectivity_{horizon}mo.npz'
        np.savez(out_path, conn=conn, dist=dist_matrix,
                 lat=stations['lat'].values, lon=stations['lon'].values)
        print(f'Saved {out_path}')

        upper  = np.triu_indices(n, k=1)
        dists  = dist_matrix[upper]
        conns  = conn[upper]
        conn_log = np.log10(conns + 1e-10)

        fig, ax = plt.subplots(figsize=(7, 5))
        ax.scatter(dists, conn_log, alpha=0.3, s=8, color='steelblue')
        ax.set_xlabel('Geographic distance (km)')
        ax.set_ylabel('log10(transport connectivity weight)')
        ax.set_title(f'Transport connectivity vs distance ({horizon}-month horizon)')
        r = np.corrcoef(dists, conn_log)[0, 1]
        ax.text(0.05, 0.95, f'r = {r:.3f}', transform=ax.transAxes,
                va='top', fontsize=10)
        fig_path = f'{OUT_DIR}/transport_connectivity_{horizon}mo.png'
        fig.savefig(fig_path, dpi=150, bbox_inches='tight')
        plt.close()
        print(f'r = {r:.3f}  saved {fig_path}')

    topaz_ds.close()
    print('\nDone.')
