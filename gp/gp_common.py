# gp/gp_common.py
# Shared helpers for the gp/ scripts: data loading with the same filtering
# and station-key convention as gnn/run_full_ablation_multiseed.py, chordal
# distances on the sphere, and the identical 20 station-level splits.
# Run everything from the repo root.

import numpy as np
import pandas as pd

RESIDUALS_CSV = "validation/obs_vs_sim_residuals.csv"
CONN_6MO = "validation/transport_connectivity_6mo.npz"
CONN_12MO = "validation/transport_connectivity_12mo.npz"
RESIDUAL_COL = "residual"
LAT_COL, LON_COL = "lat", "lon"
ROUND_DECIMALS = 4          # same as gnn/*
TRAIN_FRAC = 0.70           # same as gnn/*
VAL_FRAC = 0.15
N_SEEDS = 20
SEEDS = list(range(N_SEEDS))
R_EARTH_KM = 6371.0

# Exhaustive hand labeling from gnn/compare_models_by_region.py (station ids
# index the connectivity-matrix station order). SBJ = shelfbreak jet /
# Mackenzie area; includes stations 29 and 32.
SBJ_IDS = [8, 10, 11, 14, 18, 19, 20, 21, 22, 24, 26, 27, 28, 29, 30, 31, 32,
           33, 34, 36, 37, 41, 42, 45, 49, 50]


def station_key_series(df):
    return (df[LAT_COL].round(ROUND_DECIMALS).astype(str) + "_" +
            df[LON_COL].round(ROUND_DECIMALS).astype(str))


def load_residuals(verbose=True):
    """Load residuals with the same filtering as the ablation scripts and
    attach station_key and station_id (connectivity-matrix order)."""
    df = pd.read_csv(RESIDUALS_CSV)
    n0 = len(df)
    if "matched_cell_is_land" in df.columns:
        df = df[df["matched_cell_is_land"] == False].reset_index(drop=True)
    n_land = n0 - len(df)
    df["station_key"] = station_key_series(df)

    d6 = np.load(CONN_6MO)
    sta_lat, sta_lon = d6["lat"], d6["lon"]
    station_order = [f"{round(la, ROUND_DECIMALS)}_{round(lo, ROUND_DECIMALS)}"
                     for la, lo in zip(sta_lat, sta_lon)]
    sta_idx = {s: i for i, s in enumerate(station_order)}
    in_conn = df["station_key"].isin(sta_idx.keys())
    n_noconn = int((~in_conn).sum())
    df = df[in_conn].reset_index(drop=True)
    df["station_id"] = df["station_key"].map(sta_idx).astype(int)
    df["is_sbj"] = df["station_id"].isin(SBJ_IDS)
    if verbose:
        print(f"{n0} rows in {RESIDUALS_CSV}; dropped {n_land} land-matched, "
              f"{n_noconn} not in connectivity matrix; {len(df)} rows, "
              f"{df['station_key'].nunique()} unique stations")
    return df


def unit_vectors(lat_deg, lon_deg):
    la = np.radians(np.asarray(lat_deg, dtype=float))
    lo = np.radians(np.asarray(lon_deg, dtype=float))
    return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo),
                     np.sin(la)], axis=-1)


def chordal_km(lat1, lon1, lat2=None, lon2=None):
    """Chordal (straight-line through the sphere) distance in km.
    With only (lat1, lon1): full pairwise matrix."""
    a = unit_vectors(lat1, lon1)
    b = a if lat2 is None else unit_vectors(lat2, lon2)
    diff = a[:, None, :] - b[None, :, :]
    return R_EARTH_KM * np.sqrt(np.maximum((diff ** 2).sum(-1), 0.0))


def station_split(all_stations, seed):
    """Verbatim split logic from gnn/run_full_ablation_multiseed.py and
    gnn/train_kriging_baseline_multiseed.py: all_stations must be the
    sorted list of unique station keys."""
    rng = np.random.default_rng(seed)
    stations = np.array(all_stations)
    rng.shuffle(stations)
    n_tr = int(round(TRAIN_FRAC * len(stations)))
    n_va = int(round(VAL_FRAC * len(stations)))
    tr_s = set(stations[:n_tr])
    va_s = set(stations[n_tr:n_tr + n_va])
    te_s = set(stations[n_tr + n_va:])
    return tr_s, va_s, te_s
