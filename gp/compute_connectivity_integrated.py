"""
compute_connectivity_integrated.py
Time-integrated (exposure) connectivity. Derived from
gp/compute_connectivity_fullfield.py (which is left as is). For each of the
123 station pulses, the layer-1 field is accumulated over EVERY upwind step
from release (E += C after each step), and the cumulative field is saved at
month 6 and month 12 (float32), together with the float64 station-sampled
exposure rows. Also saves the plain snapshot rows at 6/12 months so the
START_STEP=150 member can be checked against the existing npz.
START_STEP comes from the environment (SLURM array, see
gp/run_connectivity_integrated.slurm): 144/147/150/153 = Jan/Apr/Jul/Oct 2016.
Output: /scratch/sphill86/pfas_connectivity_integrated/start_<STEP>/
Run from repo root. SMOKE=1 runs a tiny version into SMOKE_OUT_DIR.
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
BASE_DIR   = '/scratch/sphill86/pfas_connectivity_integrated'

DT          = 3600.0
START_STEP  = int(os.environ.get('START_STEP', '150'))
N_MONTHS    = 12
SNAP_MONTHS = (6, 12)
STEPS_PER_MONTH = int(round((365.25 / 12.0 * 86400.0) / DT))  # 730 at DT=3600s

SMOKE = os.environ.get('SMOKE', '0') == '1'
OUT_DIR = f'{BASE_DIR}/start_{START_STEP}'
if SMOKE:
    OUT_DIR = os.environ.get('SMOKE_OUT_DIR', '/tmp/pfas_conn_int_smoke') + f'/start_{START_STEP}'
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


G = {}


def pulse_path(src):
    return f'{OUT_DIR}/pulse_{src:03d}.npz'


def sample_rows(F, src, station_idx):
    n = len(station_idx)
    row = np.zeros(n)
    for dst in range(n):
        if dst == src:
            continue
        di, dj = station_idx[dst]
        row[dst] = F[di, dj]
    return row


def run_pulse_exposure(src):
    out = pulse_path(src)
    if os.path.exists(out):
        return src, 'skipped', 0.0
    t0 = time.time()
    grid, vx_list, vy_list = G['grid'], G['vx'], G['vy']
    station_idx = G['station_idx']
    si, sj = station_idx[src]
    C = np.zeros((grid['nlat'], grid['nlon']), dtype=np.float64)
    C[si, sj] = 1.0
    C[grid['land_mask']] = 0.0
    E = np.zeros_like(C)            # cumulative exposure, sum of C over steps
    exp_fields, exp_rows, snap_rows, mass, nsteps = {}, {}, {}, {}, {}
    step = 0
    for t in range(N_MONTHS):
        for _ in range(STEPS_PER_MONTH):
            C = upwind_step(C, vx_list[t], vy_list[t],
                            grid['dx'], grid['dy'], grid['land_mask'], DT)
            E += C
            step += 1
        m = t + 1
        if m in SNAP_MONTHS:
            exp_fields[m] = E.astype(np.float32)
            exp_rows[m] = sample_rows(E, src, station_idx)
            snap_rows[m] = sample_rows(C, src, station_idx)
            mass[m] = float(C.sum())
            nsteps[m] = step
    m0, m1 = SNAP_MONTHS
    tmp = out + '.tmp.npz'
    np.savez(tmp,
             exposure_6mo=exp_fields[m0], exposure_12mo=exp_fields[m1],
             exposure_row_6mo=exp_rows[m0], exposure_row_12mo=exp_rows[m1],
             snapshot_row_6mo=snap_rows[m0], snapshot_row_12mo=snap_rows[m1],
             nsteps_6mo=nsteps[m0], nsteps_12mo=nsteps[m1],
             mass_6mo=mass[m0], mass_12mo=mass[m1],
             src=src, src_i=si, src_j=sj,
             src_lat=G['lat'][src], src_lon=G['lon'][src],
             start_step=START_STEP, dt=DT, steps_per_month=STEPS_PER_MONTH,
             snap_months=np.array(SNAP_MONTHS))
    os.replace(tmp, out)
    return src, 'done', time.time() - t0


if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f'OUT_DIR = {OUT_DIR}   START_STEP = {START_STEP}   SMOKE = {SMOKE}', flush=True)
    print('Loading grid...', flush=True)
    grid = load_grid(TOPAZ_PATH)

    df = pd.read_csv(CSV_PATH)
    stations = df[['lat', 'lon']].drop_duplicates().reset_index(drop=True)
    n = len(stations)
    if SMOKE:
        n = 3
        stations = stations.iloc[:n].reset_index(drop=True)
    print(f'{n} unique stations', flush=True)

    station_idx = [latlon_to_grid_idx(r['lat'], r['lon'], grid)
                   for _, r in stations.iterrows()]
    dist_matrix = np.zeros((n, n))
    for a in range(n):
        for b in range(a+1, n):
            d = haversine_km(stations.loc[a, 'lat'], stations.loc[a, 'lon'],
                             stations.loc[b, 'lat'], stations.loc[b, 'lon'])
            dist_matrix[a, b] = dist_matrix[b, a] = d

    topaz_ds = netCDF4.Dataset(TOPAZ_PATH, decode_times=False)
    tvar = topaz_ds.variables['time']
    try:
        start_date = netCDF4.num2date(tvar[START_STEP], tvar.units).strftime('%Y-%m')
    except Exception:
        start_date = 'unknown'
    print(f'START_STEP {START_STEP} = {start_date}', flush=True)
    print(f'\nPreloading {N_MONTHS} months of layer-1 velocity from t={START_STEP}', flush=True)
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
        for src, status, secs in pool.imap_unordered(run_pulse_exposure, range(n), chunksize=1):
            done += 1
            print(f'  [{done:3d}/{n}] pulse {src:3d} {status:7s} {secs:7.1f}s  '
                  f'elapsed {(time.time()-t_start)/60:6.1f} min', flush=True)
    print(f'All pulses finished in {(time.time()-t_start)/60:.1f} min', flush=True)

    expo = {m: np.zeros((n, n)) for m in SNAP_MONTHS}
    snap = {m: np.zeros((n, n)) for m in SNAP_MONTHS}
    nsteps = {}
    for src in range(n):
        z = np.load(pulse_path(src))
        expo[SNAP_MONTHS[0]][src] = z['exposure_row_6mo']
        expo[SNAP_MONTHS[1]][src] = z['exposure_row_12mo']
        snap[SNAP_MONTHS[0]][src] = z['snapshot_row_6mo']
        snap[SNAP_MONTHS[1]][src] = z['snapshot_row_12mo']
        nsteps[SNAP_MONTHS[0]] = int(z['nsteps_6mo'])
        nsteps[SNAP_MONTHS[1]] = int(z['nsteps_12mo'])

    lines = [f'Integrated exposure run, START_STEP={START_STEP} ({start_date}), N_MONTHS={N_MONTHS}, '
             f'DT={DT}, steps/month={STEPS_PER_MONTH}, n={n}, workers={n_workers}',
             f'wall time for pulses: {(time.time()-t_start)/60:.1f} min']
    for m in SNAP_MONTHS:
        out_path = f'{OUT_DIR}/exposure_{m}mo_start{START_STEP}.npz'
        np.savez(out_path, exposure=expo[m], snapshot=snap[m], dist=dist_matrix,
                 lat=stations['lat'].values, lon=stations['lon'].values,
                 nsteps=nsteps[m], start_step=START_STEP,
                 station_i=np.array([s[0] for s in station_idx]),
                 station_j=np.array([s[1] for s in station_idx]))
        lines.append(f'saved {out_path}: exposure max={expo[m].max():.4g} (sum over {nsteps[m]} steps), '
                     f'frac exact zero={np.mean(expo[m] == 0):.3f}, '
                     f'frac < 1e-6 (of max-normalized)={np.mean(expo[m] / max(expo[m].max(), 1e-300) < 1e-6):.3f}')
        ref = f'validation/transport_connectivity_{m}mo.npz'
        if (not SMOKE) and START_STEP == 150 and os.path.exists(ref):
            r = np.load(ref)['conn']
            lines.append(f'  snapshot rows vs {ref}: max abs diff={np.abs(snap[m] - r).max():.3e}')
    tot_bytes = sum(os.path.getsize(pulse_path(s)) for s in range(n))
    lines.append(f'per-pulse files: {n}, total {tot_bytes/1e9:.2f} GB')
    report = '\n'.join(lines)
    print('\n' + report, flush=True)
    with open(f'{OUT_DIR}/run_report.txt', 'w') as f:
        f.write(report + '\n')
    print('\nDone.', flush=True)
