"""
add_dnum.py
Adds 'D_num' column to obs_vs_sim_residuals.csv.

Numerical diffusion estimate from local TOPAZ4 velocity:
    speed = sqrt(u^2 + v^2)   depth-averaged over layer (m/s)
    dx    = 0.125 deg * 111000 m/deg = 13875 m (uniform approximation)
    dt    = 30 * 24 * 3600 s  (monthly timestep)
    C     = speed * dt / dx   (Courant number)
    D_num = 0.5 * speed * dx * (1 - C)

Layer 1 (0-200m): depth indices 0-19
Layer 2 (200m+) : depth indices 20-39

Grid alignment:
    TOPAZ4 lat index = round((obs_lat - 50.0) / 0.125)
    lon index        = round((obs_lon - (-180.0)) / 0.125) % 2880

Run from repo root on Orion.
"""

import numpy as np
import pandas as pd
import netCDF4 as nc

TOPAZ_PATH = 'data/topaz4_arctic_velocity_2004_2025.nc'
CSV_PATH   = 'validation/obs_vs_sim_residuals.csv'

LAT_MIN_TOPAZ = 50.0
LON_MIN       = -180.0
SPACING       = 0.125
N_LON         = 2880

DX = 0.125 * 111000.0
DT = 30 * 24 * 3600.0

L1_DEPTH_IDX = slice(0, 20)
L2_DEPTH_IDX = slice(20, 40)


def latlon_to_topaz_idx(lat, lon):
    i = int(round((lat - LAT_MIN_TOPAZ) / SPACING))
    j = int(round((lon - LON_MIN) / SPACING)) % N_LON
    i = max(0, min(i, 320))
    return i, j


def depth_averaged_speed(vx_slice, vy_slice):
    u = float(np.nanmean(np.array(vx_slice)))
    v = float(np.nanmean(np.array(vy_slice)))
    return np.sqrt(u**2 + v**2)


def compute_dnum(speed):
    C = min(speed * DT / DX, 1.0)
    return 0.5 * speed * DX * (1.0 - C)


if __name__ == '__main__':
    df = pd.read_csv(CSV_PATH)
    d_nums = np.zeros(len(df), dtype=np.float64)

    ds = nc.Dataset(TOPAZ_PATH, decode_times=False)
    vxo = ds.variables['vxo']
    vyo = ds.variables['vyo']

    unique_steps = df['sim_step'].unique()
    print(f'Processing {len(unique_steps)} unique timesteps...')

    for t in sorted(unique_steps):
        obs_at_t = df[df['sim_step'] == t]
        print(f'  sim_step={t}  n={len(obs_at_t)}', flush=True)

        # Copy to writable numpy arrays
        vx_t = np.array(vxo[t, :, :, :])
        vy_t = np.array(vyo[t, :, :, :])

        for idx, row in obs_at_t.iterrows():
            i, j = latlon_to_topaz_idx(row['lat'], row['lon'])
            depth_sl = L1_DEPTH_IDX if int(row['layer']) == 1 else L2_DEPTH_IDX
            speed = depth_averaged_speed(vx_t[depth_sl, i, j],
                                         vy_t[depth_sl, i, j])
            d_nums[idx] = compute_dnum(speed)

    ds.close()

    df['D_num'] = d_nums

    print(df[['D_num']].describe())
    print(f"\nZero D_num: {(df['D_num'] == 0).sum()}")

    df.to_csv(CSV_PATH, index=False)
    print(f"\nWrote {len(df)} rows to {CSV_PATH}")
