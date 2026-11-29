"""Close look at one spot: terrain hillshade, tight local relief, canopy height (surface minus terrain), satellite.
Usage: detail.py dtm_folder dsm_folder out.jpg lon lat half_m"""
import sys, io, urllib.request
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from PIL import Image
from scipy import ndimage as ndi
import lidarlib as L
dtm, dsm, out, lon, lat, half = sys.argv[1], sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
crs = next(iter(L.tile_index(dtm).values()))["crs"]; x, y = L.from_lonlat(crs, lon, lat); box = (x - half, y - half, x + half, y + half)
z, _ = L.read_box(L.tile_index(dtm), box, crs); z, bad = L.fill_nan(z)
s, _ = L.read_box(L.tile_index(dsm), box, crs)
lo, la = L.to_lonlat(crs, [box[0], box[2]], [box[1], box[3]])
url = ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?"
       f"bbox={lo[0]},{la[0]},{lo[1]},{la[1]}&bboxSR=4326&imageSR={crs.split(":")[1]}&size=900,900&format=jpg&f=image")
sat = Image.open(io.BytesIO(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()))
fig, ax = plt.subplots(2, 2, figsize=(15, 15), dpi=85)
ax[0, 0].imshow(LightSource(315, 35).hillshade(z, vert_exag=8, dx=5, dy=5), cmap="gray", interpolation="nearest"); ax[0, 0].set_title(f"terrain hillshade x8, {2*half:.0f} m wide  ({lat:.5f}, {lon:.5f})")
ax[0, 1].imshow(z - ndi.gaussian_filter(z, 6), cmap="RdBu_r", vmin=-1.2, vmax=1.2, interpolation="nearest"); ax[0, 1].set_title("local relief (30 m scale) +/-1.2 m")
if s is not None:
    im = ax[1, 0].imshow(s - z, cmap="YlGn", vmin=0, vmax=8, interpolation="nearest"); ax[1, 0].set_title("vegetation height in 2011: surface minus terrain, 0-8 m")
    ax[1, 0].contour(z - ndi.gaussian_filter(z, 6), levels=[0.5], colors="k", linewidths=0.6)
    ok = np.isfinite(s)
    hi = (z - ndi.gaussian_filter(z, 6)) > 0.5
    print("veg height on bumps: median %.2f m; off bumps: %.2f m; share of bump pixels with veg<0.5 m: %.2f" % (np.nanmedian((s - z)[hi & ok]), np.nanmedian((s - z)[~hi & ok]), np.mean((s - z)[hi & ok] < 0.5)))
ax[1, 1].imshow(sat); ax[1, 1].set_title("Esri World Imagery (current)")
for q in ax.ravel(): q.set_xticks([]); q.set_yticks([])
fig.tight_layout(); fig.savefig(out, pil_kwargs={"quality": 82})
