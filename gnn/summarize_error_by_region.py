# gnn/summarize_error_by_region.py
# Extends diagnose_kriging_failures.py's output: buckets every station
# into one of {TAD, NAC, BEAUFORT_SHELFBREAK, unlabeled} and reports,
# for the FULL set of (event, seed) observations (not just top-15):
#   - mean/median rank of each group's errors (1 = worst)
#   - what fraction of the worst N errors come from each group
#   - simple summary stats per group
#
# This requires validation/kriging_failure_diagnostics.csv to already
# exist (produced by diagnose_kriging_failures.py).
#
# Run from repo root: python gnn/summarize_error_by_region.py

import numpy as np
import pandas as pd

DIAG_CSV = "validation/kriging_failure_diagnostics.csv"

# Complete, exhaustive labeling of all 123 stations into six circulation
# regions, assigned by hand from domain knowledge + visual inspection of
# the interactive connectivity map (not derived from error results).
NAC_IDS = [0,1,3,5,6,7,9,12,16,25,38,44,53,69,73,76,78,79,83,88,89,93,94,95,96,97,98]
TAD_IDS = [17,35,39,43,48,54,57,70,71,75,82,85,86,87,90,91,92,99,101,102,103,104,105,106,
           107,108,109,110,111,112,113,114,115,116,117,121]
CAI_IDS = [2,4,13,15,23,40,46,58,62,63,64,66,72,80,81]
SBJ_IDS = [8,10,11,14,18,19,20,21,22,24,26,27,28,29,30,31,32,33,34,36,37,41,42,45,49,50]
POLE_IDS = [119,120,122]
BG_IDS = [47,51,52,55,56,59,60,61,65,67,68,74,77,84,100,118]

TOP_N_LIST = [10, 15, 25, 50]  # report worst-N membership at several cutoffs

df = pd.read_csv(DIAG_CSV)
print(f"{len(df)} (event, seed) records loaded from {DIAG_CSV}\n")


def region_of(station_id):
    if station_id in NAC_IDS:
        return "NAC"
    if station_id in TAD_IDS:
        return "TAD"
    if station_id in CAI_IDS:
        return "CAI"
    if station_id in SBJ_IDS:
        return "SBJ"
    if station_id in POLE_IDS:
        return "POLE"
    if station_id in BG_IDS:
        return "BG"
    return "unlabeled_UNEXPECTED"  # should not happen if labeling is exhaustive


df["region"] = df["station_id"].apply(region_of)

print("=== Region membership among all (event, seed) records ===")
print(df["region"].value_counts().to_string())
print()

print("=== Mean / median kriging abs error by region ===")
print(df.groupby("region")["kriging_abs_err"].agg(["mean", "median", "std", "count"]))
print()

# ---- Rank every record by error (1 = worst) and check region distribution ----
df["error_rank"] = df["kriging_abs_err"].rank(ascending=False, method="min")
n_total = len(df)

print("=== Mean rank by region (lower rank number = worse error) ===")
print(f"(for reference, a region with NO systematic effect should have "
      f"mean rank close to {n_total / 2:.0f}, i.e. the middle)")
print(df.groupby("region")["error_rank"].agg(["mean", "median", "count"]))
print()

print("=== Region composition of worst-N errors, at several cutoffs ===")
for top_n in TOP_N_LIST:
    worst_n = df.sort_values("kriging_abs_err", ascending=False).head(top_n)
    print(f"\n--- worst {top_n} ---")
    counts = worst_n["region"].value_counts()
    for region in ["NAC", "TAD", "CAI", "SBJ", "POLE", "BG"]:
        n_in_group_total = (df["region"] == region).sum()
        n_in_worst = counts.get(region, 0)
        expected_if_random = top_n * (n_in_group_total / n_total) if n_in_group_total else 0
        print(f"  {region:10s} {n_in_worst:3d} observed  "
              f"(expected under random: {expected_if_random:.1f}, "
              f"n_total_in_group={n_in_group_total})")

print("\nNOTE: labeling is now exhaustive across all 123 stations "
      "(NAC, TAD, CAI, SBJ, POLE, BG, plus stations 90/91 deliberately "
      "excluded as ambiguous). Any 'unlabeled_UNEXPECTED' rows indicate "
      "a station_id outside 0-122 or a labeling gap -- investigate if any "
      "appear.")