# gnn/diagnose_sbj_station_pattern.py
# Within the SBJ (shelfbreak jet) region specifically, breaks kriging
# error down BY INDIVIDUAL STATION rather than pooling the whole region
# together -- checks whether catastrophic errors are concentrated at a
# few specific stations, or spread roughly evenly across all SBJ stations.
#
# Also pulls each catastrophic case's nearest training-set neighbors and
# their residual values, to check whether nearby training points show
# wildly inconsistent residuals (candidate explanation: sharp local
# gradient in the true bias itself, not just in features).
#
# Requires validation/model_comparison_by_region.csv (from
# compare_models_by_region.py) and the raw residuals CSV.
#
# Run from repo root: python gnn/diagnose_sbj_station_pattern.py

import numpy as np
import pandas as pd

RESIDUALS_CSV = "validation/obs_vs_sim_residuals.csv"
CONN_6MO = "validation/transport_connectivity_6mo.npz"
MODEL_COMPARISON_CSV = "validation/model_comparison_by_region.csv"
RESIDUAL_COL = "residual"
LAT_COL = "lat"
LON_COL = "lon"
ROUND_DECIMALS = 4
CATASTROPHIC_THRESHOLD = 0.05  # abs error above this = "catastrophic", tune as needed
N_NEIGHBORS = 5

d6 = np.load(CONN_6MO)
ref_lat, ref_lon = d6["lat"], d6["lon"]

def station_key(la, lo):
    return f"{round(la, ROUND_DECIMALS)}_{round(lo, ROUND_DECIMALS)}"

station_order = [station_key(la, lo) for la, lo in zip(ref_lat, ref_lon)]

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

# ---- Load per-event results from the model comparison run ----
rec_df = pd.read_csv(MODEL_COMPARISON_CSV)
sbj = rec_df[rec_df["region"] == "SBJ"].copy()
print(f"{len(sbj)} (event, seed) SBJ observations loaded\n")

# ---- Station-level breakdown WITHIN SBJ ----
print("=== Kriging error by individual station, within SBJ ===")
station_stats = sbj.groupby("station_id")["kriging_abs_err"].agg(
    ["mean", "median", "std", "max", "count"]
).sort_values("mean", ascending=False)
print(station_stats.to_string())
print()

n_catastrophic = (sbj["kriging_abs_err"] > CATASTROPHIC_THRESHOLD).sum()
print(f"{n_catastrophic}/{len(sbj)} SBJ observations exceed "
      f"catastrophic threshold ({CATASTROPHIC_THRESHOLD})\n")

print("=== Which stations account for catastrophic errors? ===")
cat = sbj[sbj["kriging_abs_err"] > CATASTROPHIC_THRESHOLD]
print(cat["station_id"].value_counts().to_string())
print()

# ---- For each catastrophic case, look at nearest training-set neighbors ----
# NOTE: we don't have direct access to which stations were in TRAIN for
# each seed from model_comparison_by_region.csv, so this uses ALL other
# events (from the raw residuals CSV) as a proxy neighborhood -- an
# approximation, since the true training set varies per seed. Good enough
# for a first look at whether nearby residuals are locally inconsistent.
df_raw = pd.read_csv(RESIDUALS_CSV)
if "matched_cell_is_land" in df_raw.columns:
    df_raw = df_raw[df_raw["matched_cell_is_land"] == False].reset_index(drop=True)
df_raw["station_key"] = (
    df_raw[LAT_COL].round(ROUND_DECIMALS).astype(str) + "_" +
    df_raw[LON_COL].round(ROUND_DECIMALS).astype(str)
)
sta_idx = {s: i for i, s in enumerate(station_order)}
df_raw["station_id"] = df_raw["station_key"].map(sta_idx)
df_raw = df_raw[df_raw["station_id"].notna()].reset_index(drop=True)
df_raw["station_id"] = df_raw["station_id"].astype(int)

print("=== Nearest-neighbor residual consistency for catastrophic SBJ stations ===")
catastrophic_stations = cat["station_id"].unique()
for sid in catastrophic_stations:
    row = df_raw[df_raw["station_id"] == sid]
    if len(row) == 0:
        continue
    slat, slon = row.iloc[0][LAT_COL], row.iloc[0][LON_COL]
    own_residual = row[RESIDUAL_COL].mean()  # if multiple events at this station

    others = df_raw[df_raw["station_id"] != sid].copy()
    others["dist_km"] = haversine_km(slat, slon, others[LAT_COL].values, others[LON_COL].values)
    nearest = others.nsmallest(N_NEIGHBORS, "dist_km")

    print(f"\nstation {sid}: own mean residual = {own_residual:+.4f}")
    print(f"  nearest {N_NEIGHBORS} other events (any station):")
    for _, nrow in nearest.iterrows():
        print(f"    station {int(nrow['station_id']):3d}  dist={nrow['dist_km']:6.1f}km  "
              f"residual={nrow[RESIDUAL_COL]:+.4f}  "
              f"diff_from_own={abs(nrow[RESIDUAL_COL] - own_residual):.4f}")
    neighbor_residual_std = nearest[RESIDUAL_COL].std()
    print(f"  std of nearest-neighbor residuals: {neighbor_residual_std:.4f} "
          f"(high = locally inconsistent residuals nearby, "
          f"consistent with a sharp local gradient in the true bias)")