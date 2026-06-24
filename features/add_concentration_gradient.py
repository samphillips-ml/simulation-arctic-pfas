"""
add_concentration_gradient.py
Adds 'grad_magnitude' column to obs_vs_sim_residuals.csv.

For each observation, finds the matching grid cell in
FINAL_simulation_pfoa-20_06_2026.nc at the correct sim_step and layer,
then computes the finite-difference gradient magnitude using the 4
cardinal neighbors (N/S/E/W). Units: ng/L per degree.

Run from repo root on Orion.
"""

import numpy as np
import pandas as pd
import netCDF4 as nc

NC_PATH  = 'output/FINAL_simulation_pfoa-20_06_2026.nc'
CSV_PATH = 'validation/obs_vs_sim_residuals.csv'

LAT_MIN     = 60.0
LON_MIN     = -180.0
SPACING     = 0.125
N_LAT       = 241
N_LON       = 2880


def latlon_to_idx(lat, lon):
    i = int(round((lat - LAT_MIN) / SPACING))
    j = int(round((lon - LON_MIN) / SPACING))
    i = max(1, min(i, N_LAT - 2))   # keep away from edges for neighbors
    j = j % N_LON                    # lon wraps
    return i, j


def compute_gradient(field, i, j):
    """
    Central finite difference on a regular 0.125deg grid.
    field: 2D array (lat, lon) for one timestep/layer.
    Returns gradient magnitude in ng/L per degree.
    """
    dC_dlat = (field[i+1, j] - field[i-1, j]) / (2 * SPACING)
    j_west  = (j - 1) % N_LON
    j_east  = (j + 1) % N_LON
    dC_dlon = (field[i, j_east] - field[i, j_west]) / (2 * SPACING)
    return float(np.sqrt(dC_dlat**2 + dC_dlon**2))


if __name__ == '__main__':
    df = pd.read_csv(CSV_PATH)

    grads = []
    ds = nc.Dataset(NC_PATH)
    C1 = ds.variables['C_layer1']   # (264, 241, 2880) -- lazy loaded
    C2 = ds.variables['C_layer2']

    for _, row in df.iterrows():
        t = int(row['sim_step'])
        i, j = latlon_to_idx(row['lat'], row['lon'])

        # Load a minimal spatial slice: just the 3x3 neighborhood
        i_sl = slice(i-1, i+2)
        j_indices = [(j-1) % N_LON, j, (j+1) % N_LON]

        if int(row['layer']) == 1:
            patch = C1[t, i_sl, :][:, j_indices]
        else:
            patch = C2[t, i_sl, :][:, j_indices]

        # patch is 3x3; center is [1,1]
        dC_dlat = (patch[2, 1] - patch[0, 1]) / (2 * SPACING)
        dC_dlon = (patch[1, 2] - patch[1, 0]) / (2 * SPACING)
        grads.append(float(np.sqrt(dC_dlat**2 + dC_dlon**2)))

    ds.close()

    df['grad_magnitude'] = grads

    print(df[['grad_magnitude']].describe())
    print(f"\nZero gradients: {(df['grad_magnitude'] == 0).sum()}")

    df.to_csv(CSV_PATH, index=False)
    print(f"\nWrote {len(df)} rows to {CSV_PATH}")
