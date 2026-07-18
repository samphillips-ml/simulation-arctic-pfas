# gnn/make_station_split.py
# Computes the station-level train/val/test split ONCE and saves it,
# so both train_bias_correction.py and train_kriging_baseline.py use the
# identical split rather than each re-deriving their own from a seed.
#
# Run from repo root: python gnn/make_station_split.py
# Produces: validation/station_split.csv  (columns: station_key, split)

import numpy as np
import pandas as pd

RESIDUALS_CSV = "validation/obs_vs_sim_residuals.csv"
OUT_PATH = "validation/station_split.csv"
SEED = 42
ROUND_DECIMALS = 4
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
# remaining ~0.15 goes to test

df = pd.read_csv(RESIDUALS_CSV)
print(f"{len(df)} rows loaded from {RESIDUALS_CSV}")

if "matched_cell_is_land" in df.columns:
    before = len(df)
    df = df[df["matched_cell_is_land"] == False].reset_index(drop=True)
    print(f"dropped {before - len(df)} land-matched rows, {len(df)} remain")

df["station_key"] = (
    df["lat"].round(ROUND_DECIMALS).astype(str) + "_" +
    df["lon"].round(ROUND_DECIMALS).astype(str)
)

stations = sorted(df["station_key"].unique())  # sorted -> deterministic order
print(f"{len(stations)} unique stations")

rng = np.random.default_rng(SEED)
stations = np.array(stations)
rng.shuffle(stations)

n_tr = int(round(TRAIN_FRAC * len(stations)))
n_va = int(round(VAL_FRAC * len(stations)))

split_map = {}
for s in stations[:n_tr]:
    split_map[s] = "train"
for s in stations[n_tr:n_tr + n_va]:
    split_map[s] = "val"
for s in stations[n_tr + n_va:]:
    split_map[s] = "test"

out = pd.DataFrame({
    "station_key": list(split_map.keys()),
    "split": list(split_map.values()),
})
out.to_csv(OUT_PATH, index=False)

counts = out["split"].value_counts()
print(f"\nSaved {OUT_PATH}")
print(f"stations -- train {counts.get('train', 0)}, "
      f"val {counts.get('val', 0)}, test {counts.get('test', 0)}")