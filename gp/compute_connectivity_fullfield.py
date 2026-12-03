"""
compute_connectivity_fullfield.py
Full-field rerun of features/compute_transport_connectivity.py (that file is
left untouched). Differences:
  * only the 12-month loop is run, START_STEP = 150 as before;
  * for each of the 123 station pulses the full layer-1 field is saved at
    6 and 12 months (float32) to OUT_DIR on scratch, one npz per pulse;
  * pulses run in a multiprocessing pool over the job's CPUs;
  * the station-sampled 123x123 matrices (float64, sampled before the cast)
    are assembled from this run and compared with the existing
    validation/transport_connectivity_{6,12}mo.npz (max abs diff).
Run from repo root (see gp/run_connectivity_fullfield.slurm).
SMOKE=1 runs a tiny version into the scratchpad for a syntax/plumbing check.
"""

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
import sys
import time
sys.path.insert(0, 'simulation')

import numpy as np
import pandas as pd
import netCDF4
from multiprocessing import Pool
from math import radians, sin, cos, asin, sqrt

from grid_utils import load_grid
from advection import upwind_step
from simulate import _dz, layer_mean_velocity

TOPAZ_PATH = 'data/topaz4_arctic_velocity_2004_2025.nc'
CSV_PATH   = 'validation/obs_vs_sim_residuals.csv'
OUT_DIR    = '/scratch/sphill86/pfas_connectivity_fullfield'
REF_NPZ    = {6: 'validation/transport_connectivity_6mo.npz',
              12: 'validation/transport_connectivity_12mo.npz'}

DT          = 3600.0
START_STEP  = 150
N_MONTHS    = 12
SNAP_MONTHS = (6, 12)
STEPS_PER_MONTH = int(round((365.25 / 12.0 * 86400.0) / DT))  # 730 at DT=3600s

SMOKE = os.environ.get('SMOKE', '0') == '1'
if SMOKE:
    OUT_DIR = os.environ.get('SMOKE_OUT_DIR', '/tmp/pfas_conn_smoke')
    N_MONTHS, SNAP_MONTHS, STEPS_PER_MONTH = 2, (1, 2), 2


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


# Shared state, filled in the parent before the pool forks.
G = {}


def pulse_path(src):
    return f'{OUT_DIR}/pulse_{src:03d}.npz'


def run_pulse_snapshots(src):
    """Run one 12-month pulse, saving float32 fields at SNAP_MONTHS and the
    float64 station-sampled rows. Skips pulses already on disk (resume)."""
    out = pulse_path(src)
    if os.path.exists(out):
        return src, 'skipped', 0.0
    t0 = time.time()
    grid, vx_list, vy_list = G['grid'], G['vx'], G['vy']
    station_idx = G['station_idx']
    n = len(station_idx)
    si, sj = station_idx[src]
    C = np.zeros((grid['nlat'], grid['nlon']), dtype=np.float64)
    C[si, sj] = 1.0
    C[grid['land_mask']] = 0.0
    fields, rows, mass = {}, {}, {}
    for t in range(N_MONTHS):
        for _ in range(STEPS_PER_MONTH):
            C = upwind_step(C, vx_list[t], vy_list[t],
                            grid['dx'], grid['dy'], grid['land_mask'], DT)
        m = t + 1
        if m in SNAP_MONTHS:
            row = np.zeros(n)
            for dst in range(n):
                if dst == src:
                    continue
                di, dj = station_idx[dst]
                row[dst] = C[di, dj]
            fields[m] = C.astype(np.float32)
            rows[m] = row
            mass[m] = float(C.sum())
    tmp = out + '.tmp.npz'
    np.savez(tmp,
             field_6mo=fields[SNAP_MONTHS[0]], field_12mo=fields[SNAP_MONTHS[1]],
             conn_row_6mo=rows[SNAP_MONTHS[0]], conn_row_12mo=rows[SNAP_MONTHS[1]],
             mass_6mo=mass[SNAP_MONTHS[0]], mass_12mo=mass[SNAP_MONTHS[1]],
             src=src, src_i=si, src_j=sj,
             src_lat=G['lat'][src], src_lon=G['lon'][src],
             start_step=START_STEP, dt=DT, steps_per_month=STEPS_PER_MONTH,
             snap_months=np.array(SNAP_MONTHS))
    os.replace(tmp, out)
    return src, 'done', time.time() - t0


if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'OUT_DIR = {OUT_DIR}   SMOKE = {SMOKE}', flush=True)
    print('Loading grid...', flush=True)
    grid = load_grid(TOPAZ_PATH)

    df = pd.read_csv(CSV_PATH)
    stations = df[['lat', 'lon']].drop_duplicates().reset_index(drop=True)
    n = len(stations)
    if SMOKE:
        n = 3
        stations = stations.iloc[:n].reset_index(drop=True)
    print(f'{n} unique stations', flush=True)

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

    topaz_ds = netCDF4.Dataset(TOPAZ_PATH, decode_times=False)

    # Sanity check: one upwind step, verify mass conservation (as original)
    print('\nRunning mass conservation check...', flush=True)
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
          f'ratio: {mass_after/mass_before:.4f}', flush=True)

    print(f'\nPreloading {N_MONTHS} months of layer-1 velocity from t={START_STEP}',
          flush=True)
    vx_list, vy_list = preload_velocities(topaz_ds, grid, START_STEP, N_MONTHS)
    topaz_ds.close()

    G.update(grid=grid, vx=vx_list, vy=vy_list, station_idx=station_idx,
             lat=stations['lat'].values, lon=stations['lon'].values)

    n_workers = int(os.environ.get('SLURM_CPUS_PER_TASK') or os.cpu_count() or 1)
    n_workers = max(1, min(n_workers, n))
    print(f'\nRunning {n} pulses x {N_MONTHS} months with {n_workers} workers '
          f'({STEPS_PER_MONTH} steps/month)', flush=True)
    t_start = time.time()
    done = 0
    with Pool(n_workers) as pool:
        for src, status, secs in pool.imap_unordered(run_pulse_snapshots, range(n),
                                                     chunksize=1):
            done += 1
            print(f'  [{done:3d}/{n}] pulse {src:3d} {status:7s} {secs:7.1f}s  '
                  f'elapsed {(time.time()-t_start)/60:6.1f} min', flush=True)
    print(f'All pulses finished in {(time.time()-t_start)/60:.1f} min', flush=True)

    # Assemble station-sampled matrices (float64 rows saved by workers)
    conn = {m: np.zeros((n, n)) for m in SNAP_MONTHS}
    mass = {m: np.zeros(n) for m in SNAP_MONTHS}
    for src in range(n):
        z = np.load(pulse_path(src))
        conn[SNAP_MONTHS[0]][src] = z['conn_row_6mo']
        conn[SNAP_MONTHS[1]][src] = z['conn_row_12mo']
        mass[SNAP_MONTHS[0]][src] = float(z['mass_6mo'])
        mass[SNAP_MONTHS[1]][src] = float(z['mass_12mo'])

    lines = [f'Full-field rerun, START_STEP={START_STEP}, N_MONTHS={N_MONTHS}, '
             f'DT={DT}, steps/month={STEPS_PER_MONTH}, n={n}, workers={n_workers}',
             f'wall time for pulses: {(time.time()-t_start)/60:.1f} min']
    for m in SNAP_MONTHS:
        out_path = f'{OUT_DIR}/transport_connectivity_{m}mo_rerun.npz'
        np.savez(out_path, conn=conn[m], dist=dist_matrix,
                 lat=stations['lat'].values, lon=stations['lon'].values,
                 station_i=np.array([s[0] for s in station_idx]),
                 station_j=np.array([s[1] for s in station_idx]),
                 mass_remaining=mass[m])
        lines.append(f'saved {out_path}; mass remaining in domain: '
                     f'median {np.median(mass[m]):.4f}, min {mass[m].min():.4f}')
        if (not SMOKE) and m in REF_NPZ and os.path.exists(REF_NPZ[m]):
            ref = np.load(REF_NPZ[m])
            same_sta = (np.allclose(ref['lat'], stations['lat'].values) and
                        np.allclose(ref['lon'], stations['lon'].values))
            d = np.abs(conn[m] - ref['conn'])
            rel = d.max() / max(ref['conn'].max(), 1e-300)
            lines.append(f'{m}mo vs {REF_NPZ[m]}: station order identical={same_sta}; '
                         f'max abs diff={d.max():.3e} (ref max={ref["conn"].max():.3e}, '
                         f'rel to ref max={rel:.2e}); mean abs diff={d.mean():.3e}; '
                         f'allclose(rtol=1e-6, atol=1e-12)={np.allclose(conn[m], ref["conn"], rtol=1e-6, atol=1e-12)}')
            lines.append(f'{m}mo dist matrix max abs diff={np.abs(dist_matrix - ref["dist"]).max():.3e}')
    tot_bytes = sum(os.path.getsize(pulse_path(s)) for s in range(n))
    lines.append(f'per-pulse files: {n}, total {tot_bytes/1e9:.2f} GB')
    report = '\n'.join(lines)
    print('\n' + report, flush=True)
    with open(f'{OUT_DIR}/reproduction_check.txt', 'w') as f:
        f.write(report + '\n')
    print('\nDone.', flush=True)
