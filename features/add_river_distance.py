"""
add_river_distance.py
Adds 'river_dist_km' column to obs_vs_sim_residuals.csv.
River mouth coordinates from simulation/sources.py (authoritative).
Run from repo root on Orion.
"""

import numpy as np
import pandas as pd
from math import radians, cos, sin, asin, sqrt

RIVER_MOUTHS = {
    'Lena':          (74.000,  126.500),
    'Yenisei':       (73.750,   82.000),
    'Ob':            (72.500,   73.625),
    'Mackenzie':     (70.000, -134.000),
    'Kolyma':        (70.000,  162.125),
    'Pechora':       (69.125,   54.000),
    'Yana':          (71.750,  136.500),
    'Indigirka':     (71.750,  151.750),
    'Olenek':        (73.500,  122.500),
    'NorthernDvina': (70.500,   38.250),
}

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 2*R*asin(sqrt(max(0.0, min(1.0, a))))

def nearest_river_distance_km(lat, lon):
    return min(
        haversine_km(lat, lon, rlat, rlon)
        for rlat, rlon in RIVER_MOUTHS.values()
    )

if __name__ == '__main__':
    csv_path = 'validation/obs_vs_sim_residuals.csv'
    df = pd.read_csv(csv_path)

    df['river_dist_km'] = df.apply(
        lambda r: nearest_river_distance_km(r['lat'], r['lon']), axis=1
    )

    print(df[['lat', 'lon', 'river_dist_km']].describe())
    print(f"\nMin dist: {df['river_dist_km'].min():.1f} km")
    print(f"Max dist: {df['river_dist_km'].max():.1f} km")

    df.to_csv(csv_path, index=False)
    print(f"\nWrote {len(df)} rows to {csv_path}")
EOFcat > features/add_river_distance.py << 'EOF'
"""
add_river_distance.py
Adds 'river_dist_km' column to obs_vs_sim_residuals.csv.
River mouth coordinates from simulation/sources.py (authoritative).
Run from repo root on Orion.
"""

import numpy as np
import pandas as pd
from math import radians, cos, sin, asin, sqrt

RIVER_MOUTHS = {
    'Lena':          (74.000,  126.500),
    'Yenisei':       (73.750,   82.000),
    'Ob':            (72.500,   73.625),
    'Mackenzie':     (70.000, -134.000),
    'Kolyma':        (70.000,  162.125),
    'Pechora':       (69.125,   54.000),
    'Yana':          (71.750,  136.500),
    'Indigirka':     (71.750,  151.750),
    'Olenek':        (73.500,  122.500),
    'NorthernDvina': (70.500,   38.250),
}

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 2*R*asin(sqrt(max(0.0, min(1.0, a))))

def nearest_river_distance_km(lat, lon):
    return min(
        haversine_km(lat, lon, rlat, rlon)
        for rlat, rlon in RIVER_MOUTHS.values()
    )

if __name__ == '__main__':
    csv_path = 'validation/obs_vs_sim_residuals.csv'
    df = pd.read_csv(csv_path)

    df['river_dist_km'] = df.apply(
        lambda r: nearest_river_distance_km(r['lat'], r['lon']), axis=1
    )

    print(df[['lat', 'lon', 'river_dist_km']].describe())
    print(f"\nMin dist: {df['river_dist_km'].min():.1f} km")
    print(f"Max dist: {df['river_dist_km'].max():.1f} km")

    df.to_csv(csv_path, index=False)
    print(f"\nWrote {len(df)} rows to {csv_path}")
