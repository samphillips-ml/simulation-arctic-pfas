# gnn/add_station_ids.py
# One-time utility: adds a clean integer `station_id` column to
# obs_vs_sim_residuals.csv, using the SAME station ordering as the
# connectivity matrices (transport_connectivity_6mo.npz / _12mo.npz),
# so station_id in the residuals CSV directly matches station indices
# used everywhere else (e.g. station_id=85 here == index 85 in conn[85,:]).
#
# This replaces the rounded-lat/lon string matching used in earlier
# scripts with a proper integer primary key, written back to disk.
#
# Run from repo root: python gnn/add_station_ids.py
# Produces: validation/obs_vs_sim_residuals_with_ids.csv (new file --
#   does NOT overwrite the original, so nothing existing breaks)

import numpy as np
import pandas as pd

RESIDUALS_CSV = "validation/obs_vs_sim_residuals.csv"
CONN_REF = "validation/transport_connectivity_6mo.npz"
OUT_CSV = "validation/obs_vs_sim_residuals_with_ids.csv"
ROUND_DECIMALS = 4

d_ref = np.load(CONN_REF)
ref_lat, ref_lon = d_ref["lat"], d_ref["lon"]

def station_key(la, lo):
    return f"{round(la, ROUND_DECIMALS)}_{round(lo, ROUND_DECIMALS)}"

# station_id i corresponds EXACTLY to conn[i, :] / conn[:, i] in the
# connectivity matrices, and to ref_lat[i], ref_lon[i]
key_to_id = {station_key(la, lo): i for i, (la, lo) in enumerate(zip(ref_lat, ref_lon))}

df = pd.read_csv(RESIDUALS_CSV)
print(f"{len(df)} rows loaded from {RESIDUALS_CSV}")

df["station_key"] = (
    df["lat"].round(ROUND_DECIMALS).astype(str) + "_" +
    df["lon"].round(ROUND_DECIMALS).astype(str)
)

df["station_id"] = df["station_key"].map(key_to_id)

n_unmatched = df["station_id"].isna().sum()
if n_unmatched:
    print(f"WARNING: {n_unmatched} rows could not be matched to a station_id "
          f"-- their (lat, lon) doesn't correspond to any station in "
          f"{CONN_REF}. These rows keep station_id = NaN; check them by hand.")
    print(df[df["station_id"].isna()][["lat", "lon", "station_key"]].drop_duplicates())
else:
    print("All rows matched successfully.")

df["station_id"] = df["station_id"].astype("Int64")  # nullable int, in case of NaN

df = df.drop(columns=["station_key"])  # no longer needed now that station_id exists

df.to_csv(OUT_CSV, index=False)
print(f"\nSaved {OUT_CSV} with new integer station_id column "
      f"({df['station_id'].nunique()} unique stations)")
print("\nFrom now on, all scripts can load this file and use station_id "
      "directly as an integer key -- no more rounding lat/lon to build a "
      "string match. station_id i corresponds exactly to row/column i in "
      "the connectivity .npz files.")