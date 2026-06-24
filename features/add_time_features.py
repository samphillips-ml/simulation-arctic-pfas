"""
add_time_features.py
Adds time-context feature columns to obs_vs_sim_residuals.csv:
  - years_since_spinup : float, sim_step / 12.0
  - sin_month          : float, seasonal encoding
  - cos_month          : float, seasonal encoding
  - river_count_active : int, number of rivers with nonzero pfoa_flux
                         in the month matching this observation's sim_step

Note: post_2016 flag omitted until the meaning of that cutoff is confirmed.

Run from repo root on Orion.
"""

import pandas as pd
import numpy as np

if __name__ == '__main__':
    csv_path  = 'validation/obs_vs_sim_residuals.csv'
    flux_path = 'data/riverine_pfoa_flux.csv'

    df   = pd.read_csv(csv_path)
    flux = pd.read_csv(flux_path)

    # --- years_since_spinup ---
    df['years_since_spinup'] = df['sim_step'] / 12.0

    # --- seasonal encoding ---
    month_idx = df['sim_step'] % 12   # 0=Jan, 11=Dec
    df['sin_month'] = np.sin(2 * np.pi * month_idx / 12.0)
    df['cos_month'] = np.cos(2 * np.pi * month_idx / 12.0)

    # --- river_count_active ---
    # For each sim_step, count rivers with pfoa_flux_kg_month > 0
    # sim_step 0 = Jan 2004 = year 2004, month 1
    flux['sim_step'] = (flux['year'] - 2004) * 12 + (flux['month'] - 1)

    active = (
        flux[flux['pfoa_flux_kg_month'] > 0]
        .groupby('sim_step')['river']
        .nunique()
        .rename('river_count_active')
    )

    df = df.merge(active, on='sim_step', how='left')
    df['river_count_active'] = df['river_count_active'].fillna(0).astype(int)

    # --- sanity checks ---
    print(df[['years_since_spinup', 'sin_month', 'cos_month',
              'river_count_active']].describe())
    print(f"\nriver_count_active value counts:")
    print(df['river_count_active'].value_counts().sort_index())

    df.to_csv(csv_path, index=False)
    print(f"\nWrote {len(df)} rows to {csv_path}")
