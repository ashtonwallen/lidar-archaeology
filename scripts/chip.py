"""Render a relief chip around a lon/lat: hillshade, local relief, and detected mounds. Usage: chip.py folder out.png lon lat [half_m] [label]"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
import lidarlib as L

folder, out, lon, lat = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
half = float(sys.argv[5]) if len(sys.argv) > 5 else 600
label = sys.argv[6] if len(sys.argv) > 6 else ""
idx = L.tile_index(folder)
for crs in sorted({v["crs"] for v in idx.values()}):
    x, y = L.from_lonlat(crs, lon, lat)
    z, tr = L.read_box(idx, (x - half, y - half, x + half, y + half), crs)
    if z is not None and np.isfinite(z).mean() > 0.3: break
else:
    sys.exit("no lidar tiles at this point")
z, bad = L.fill_nan(z)
m = L.detect_mounds(z, bad)
fig, ax = plt.subplots(1, 2, figsize=(15, 7.6), dpi=100)
ax[0].imshow(LightSource(315, 35).hillshade(z, vert_exag=6, dx=5, dy=5), cmap="gray")
ax[0].set_title(f"{label} hillshade x6  ({lat:.4f}, {lon:.4f})  {2*half:.0f} m wide  elev {np.nanmin(z):.0f}-{np.nanmax(z):.0f} m")
lr = L.local_relief(z); lr[bad] = np.nan
ax[1].imshow(lr, cmap="RdBu_r", vmin=-2.5, vmax=2.5); ax[1].set_title(f"local relief +/-2.5 m, {len(m)} detections circled")
for d in m:
    ax[1].add_patch(plt.Circle((d["c"], d["r"]), d["radius_m"] / 5 + 2, fill=False, ec="k", lw=0.8))
    ax[1].text(d["c"] + 4, d["r"] - 4, f"{d['height']:.1f}", fontsize=7)
for a in ax: a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(out)
print(len(m), "detections;", sorted([d["height"] for d in m], reverse=True)[:10])
