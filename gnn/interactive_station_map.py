# gnn/interactive_station_map.py
# Produces a standalone interactive HTML map (Plotly) of all 123 stations,
# hoverable to show station index/lat/lon. Intended for manual visual
# inspection -- find candidate pairs by eye, note their station indices,
# then investigate those specific pairs directly.
#
# Run from repo root: python gnn/interactive_station_map.py
# Requires: pip install plotly --break-system-packages  (if not already installed)
# Output: validation/figures/interactive_station_map.html
#   -- download this file and open it locally (or open directly in VS Code
#      if the Live Preview / html extension is installed)

import numpy as np
import plotly.graph_objects as go

CONN_6MO = "validation/transport_connectivity_6mo.npz"
CONN_12MO = "validation/transport_connectivity_12mo.npz"
OUT_PATH = "validation/figures/interactive_station_map.html"

TOP_K_DRAW = 8  # strongest outgoing connections per station to draw as lines

d6 = np.load(CONN_6MO)
lat, lon = d6["lat"], d6["lon"]
conn6 = d6["conn"]
conn12 = np.load(CONN_12MO)["conn"]
conn = np.maximum(conn6, conn12)
conn = np.maximum(conn, conn.T)
n = len(lat)

fig = go.Figure()

# ---- Draw connectivity lines first (so points render on top) ----
conn_nonzero = conn[conn > 1e-12]
vmax = np.percentile(conn_nonzero, 99) if len(conn_nonzero) else 1.0

edge_lon, edge_lat = [], []
for i in range(n):
    row = conn[i].copy()
    row[i] = 0
    if TOP_K_DRAW < n - 1:
        top_idx = np.argpartition(row, -TOP_K_DRAW)[-TOP_K_DRAW:]
    else:
        top_idx = np.arange(n)
    for j in top_idx:
        w = conn[i, j]
        if w <= 1e-12:
            continue
        # None-separated segments -- lets us draw many lines in one trace
        edge_lon += [lon[i], lon[j], None]
        edge_lat += [lat[i], lat[j], None]

fig.add_trace(go.Scattergeo(
    lon=edge_lon, lat=edge_lat, mode='lines',
    line=dict(width=0.6, color='rgba(70,130,180,0.35)'),
    hoverinfo='skip', showlegend=False,
))

# ---- Station points, hoverable with index/lat/lon ----
hover_text = [f"station {i}<br>lat={lat[i]:.3f}<br>lon={lon[i]:.3f}"
              for i in range(n)]

fig.add_trace(go.Scattergeo(
    lon=lon, lat=lat, mode='markers+text',
    marker=dict(size=7, color='darkred', line=dict(width=0.5, color='white')),
    text=[str(i) for i in range(n)],
    textposition='top center',
    textfont=dict(size=8, color='black'),
    hovertext=hover_text, hoverinfo='text',
    showlegend=False,
))

fig.update_geos(
    projection_type='azimuthal equal area',
    projection_rotation=dict(lat=90, lon=0),
    lataxis_range=[55, 90],
    showland=True, landcolor='rgb(230,230,230)',
    showcoastlines=True, coastlinecolor='rgb(100,100,100)',
    showocean=True, oceancolor='white',
)

fig.update_layout(
    title="Interactive station connectivity map -- hover for station index<br>"
          f"<sup>top-{TOP_K_DRAW} strongest outgoing connections shown per station</sup>",
    width=1000, height=1000,
    margin=dict(l=10, r=10, t=60, b=10),
)

fig.write_html(OUT_PATH)
print(f"saved {OUT_PATH}")
print("download this file to your local machine and open it in a browser, "
      "or use VS Code's built-in preview if you have an HTML preview "
      "extension installed. Hover over any red point to see its station "
      "index -- write down indices of interesting pairs you spot by eye.")