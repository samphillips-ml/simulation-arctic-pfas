# gnn/diagnose_kriging_failures.py
# Characterizes WHERE kriging's errors are largest, systematically, rather
# than starting from hand-picked pairs. For every test event across many
# seeds, records kriging's absolute error plus several candidate
# explanatory quantities:
#   - distance to nearest training-set station
#   - whether the station is near a TAD/NAC "boundary" (close to a
#     station of the OTHER labeled group, using the hand labels)
#   - the event's own 5 features
# Then reports simple correlations/groupings so you can see if kriging's
# failures are systematic (and where) or just noise.
#
# Run from repo root: python gnn/diagnose_kriging_failures.py

import numpy as np
import pandas as pd
from pykrige.ok import OrdinaryKriging

RESIDUALS_CSV = "validation/obs_vs_sim_residuals.csv"
CONN_6MO = "validation/transport_connectivity_6mo.npz"  # for lat/lon lookup only
RESIDUAL_COL = "residual"
LAT_COL = "lat"
LON_COL = "lon"
FEATURES = ["river_dist_km", "years_since_spinup",
            "sin_month", "cos_month", "grad_magnitude"]
ROUND_DECIMALS = 4
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
N_SEEDS = 20
SEEDS = list(range(N_SEEDS))
VARIOGRAM_MODELS = ["spherical", "exponential", "gaussian"]

# hand labels, for checking boundary-proximity as one candidate explanation
NAC_INDICES = [0,1,3,5,6,7,9,12,16,25,38,44,53,69,73,76,78,79,83,89,93,94,95,96,97,98]
TAD_INDICES = [17,35,43,48,49,54,70,71,75,87,92,101,102,103,105,106,107,108,109,110,
               111,112,113,114,116,117,121]

d6 = np.load(CONN_6MO)
ref_lat, ref_lon = d6["lat"], d6["lon"]

def station_key(la, lo):
    return f"{round(la, ROUND_DECIMALS)}_{round(lo, ROUND_DECIMALS)}"

# station_id i corresponds EXACTLY to conn[i, :] / conn[:, i] and to
# ref_lat[i], ref_lon[i] -- this is the same ordering used by every
# connectivity-derived script, now exposed as a clean integer key.
key_to_id = {station_key(la, lo): i for i, (la, lo) in enumerate(zip(ref_lat, ref_lon))}

nac_keys = {station_key(ref_lat[i], ref_lon[i]) for i in NAC_INDICES}
tad_keys = {station_key(ref_lat[i], ref_lon[i]) for i in TAD_INDICES}

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0, 1)))

df = pd.read_csv(RESIDUALS_CSV)
if "matched_cell_is_land" in df.columns:
    df = df[df["matched_cell_is_land"] == False].reset_index(drop=True)

df["station_key"] = (
    df[LAT_COL].round(ROUND_DECIMALS).astype(str) + "_" +
    df[LON_COL].round(ROUND_DECIMALS).astype(str)
)
df["station_id"] = df["station_key"].map(key_to_id)

n_unmatched = df["station_id"].isna().sum()
if n_unmatched:
    print(f"WARNING: {n_unmatched} rows have no matching station_id "
          f"(not found in connectivity matrix station list)\n")

def label_of(key):
    if key in nac_keys:
        return "NAC"
    if key in tad_keys:
        return "TAD"
    return "unlabeled"

df["group"] = df["station_key"].apply(label_of)

def kriging_fit_and_select(train_df, val_df):
    best_model, best_val_rmse = None, float("inf")
    for vmodel in VARIOGRAM_MODELS:
        try:
            ok = OrdinaryKriging(
                train_df[LON_COL].values, train_df[LAT_COL].values,
                train_df[RESIDUAL_COL].values,
                variogram_model=vmodel, verbose=False, enable_plotting=False,
            )
            pred, _ = ok.execute("points", val_df[LON_COL].values, val_df[LAT_COL].values)
            v_rmse = np.sqrt(np.mean((np.asarray(pred) - val_df[RESIDUAL_COL].values) ** 2))
            if v_rmse < best_val_rmse:
                best_val_rmse, best_model = v_rmse, vmodel
        except Exception:
            continue
    return best_model


records = []

for seed in SEEDS:
    rng = np.random.default_rng(seed)
    stations = np.array(sorted(df["station_key"].unique()))
    rng.shuffle(stations)
    n_tr = int(round(TRAIN_FRAC * len(stations)))
    n_va = int(round(VAL_FRAC * len(stations)))
    tr_s = set(stations[:n_tr])
    va_s = set(stations[n_tr:n_tr + n_va])
    te_s = set(stations[n_tr + n_va:])

    tr = df["station_key"].isin(tr_s).values
    va = df["station_key"].isin(va_s).values
    te = df["station_key"].isin(te_s).values

    train_df = df[tr]
    val_df = df[va]
    test_df = df[te]

    best_model = kriging_fit_and_select(train_df, val_df)
    if best_model is None:
        continue

    trainval_df = pd.concat([train_df, val_df])
    ok = OrdinaryKriging(
        trainval_df[LON_COL].values, trainval_df[LAT_COL].values,
        trainval_df[RESIDUAL_COL].values,
        variogram_model=best_model, verbose=False, enable_plotting=False,
    )
    pred_test, var_test = ok.execute(
        "points", test_df[LON_COL].values, test_df[LAT_COL].values
    )
    pred_test = np.asarray(pred_test)
    var_test = np.asarray(var_test)

    # distance from each test point to its NEAREST training point
    train_lats = trainval_df[LAT_COL].values
    train_lons = trainval_df[LON_COL].values

    for k, (idx, row) in enumerate(test_df.iterrows()):
        dists_to_train = haversine_km(row[LAT_COL], row[LON_COL], train_lats, train_lons)
        nearest_dist = dists_to_train.min()

        # is this event's station's group different from its nearest
        # training neighbor's group? (candidate "boundary" indicator)
        nearest_train_idx = dists_to_train.argmin()
        nearest_group = trainval_df.iloc[nearest_train_idx]["group"]
        cross_group = (row["group"] != nearest_group) and (row["group"] != "unlabeled") and (nearest_group != "unlabeled")

        abs_err = abs(pred_test[k] - row[RESIDUAL_COL])
        rec = {
            "seed": seed,
            "station_id": row["station_id"],
            "station_key": row["station_key"],
            "group": row["group"],
            "true_residual": row[RESIDUAL_COL],
            "kriging_pred": pred_test[k],
            "kriging_abs_err": abs_err,
            "kriging_variance": var_test[k],
            "nearest_train_dist_km": nearest_dist,
            "nearest_train_group": nearest_group,
            "cross_group_nearest": cross_group,
        }
        for feat in FEATURES:
            rec[feat] = row[feat]
        records.append(rec)

rec_df = pd.DataFrame(records)
print(f"{len(rec_df)} (event, seed) test observations collected across "
      f"{rec_df['seed'].nunique()} seeds\n")

print("=== Overall kriging error stats ===")
print(f"mean abs err: {rec_df['kriging_abs_err'].mean():.4f}")
print(f"median abs err: {rec_df['kriging_abs_err'].median():.4f}")
print(f"90th pctile abs err: {rec_df['kriging_abs_err'].quantile(0.9):.4f}\n")

print("=== Error vs distance to nearest training point ===")
corr = rec_df["nearest_train_dist_km"].corr(rec_df["kriging_abs_err"])
print(f"correlation(nearest_train_dist_km, abs_err) = {corr:.3f}")
# bucket into quartiles for a clearer view
rec_df["dist_quartile"] = pd.qcut(rec_df["nearest_train_dist_km"], 4, labels=["Q1(closest)", "Q2", "Q3", "Q4(farthest)"])
print(rec_df.groupby("dist_quartile", observed=True)["kriging_abs_err"].agg(["mean", "std", "count"]))
print()

print("=== Error vs kriging's OWN reported variance (is kriging's confidence calibrated?) ===")
corr_var = rec_df["kriging_variance"].corr(rec_df["kriging_abs_err"])
print(f"correlation(kriging_variance, abs_err) = {corr_var:.3f}  "
      f"(positive = kriging's own uncertainty estimate tracks real error, good)\n")

print("=== Error: cross-group-nearest-neighbor vs same-group-nearest-neighbor ===")
if rec_df["cross_group_nearest"].sum() > 0:
    grp = rec_df.groupby("cross_group_nearest")["kriging_abs_err"].agg(["mean", "std", "count"])
    print(grp)
    print("\n(True row = event's nearest training station is in the OTHER "
          "labeled circulation group -- candidate 'boundary' cases where "
          "kriging's geographic-smoothness assumption may be violated)")
else:
    print("No cross-group-nearest cases found in this sample of seeds/events.")
print()

print("=== Error vs each feature (correlation) ===")
for feat in FEATURES:
    c = rec_df[feat].corr(rec_df["kriging_abs_err"])
    print(f"  {feat:20s} r = {c:+.3f}")

print("\n=== Worst 15 individual (event, seed) errors -- inspect for patterns ===")
worst = rec_df.sort_values("kriging_abs_err", ascending=False).head(15)
print(worst[["seed", "station_id", "station_key", "group", "kriging_abs_err",
             "nearest_train_dist_km", "cross_group_nearest"]].to_string(index=False))

rec_df.to_csv("validation/kriging_failure_diagnostics.csv", index=False)
print("\nSaved full records to validation/kriging_failure_diagnostics.csv")