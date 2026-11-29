"""Three-panel review sheet per cluster: hillshade, local relief with detections, current satellite image.
Usage: sheet.py folder clusters.csv outdir first last [half_m]"""
import sys, csv, io, os, urllib.request
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from PIL import Image
import lidarlib as L

folder, cl, outdir, a, b = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
half = float(sys.argv[6]) if len(sys.argv) > 6 else 450
os.makedirs(outdir, exist_ok=True)
idx = L.tile_index(folder); crs = next(iter(idx.values()))["crs"]
rows = list(csv.DictReader(open(cl)))[a:b]
for i, c in enumerate(rows, a):
    lon, lat = float(c["lon"]), float(c["lat"])
    x, y = L.from_lonlat(crs, lon, lat)
    box = (x - half, y - half, x + half, y + half)
    z, tr = L.read_box(idx, box, crs)
    if z is None: continue
    z, bad = L.fill_nan(z); m = L.detect_mounds(z, bad)
    lo, la = L.to_lonlat(crs, [box[0], box[2]], [box[1], box[3]])
    url = ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?"
           f"bbox={lo[0]},{la[0]},{lo[1]},{la[1]}&bboxSR=4326&imageSR={crs.split(":")[1]}&size=700,700&format=jpg&f=image")
    try:
        sat = Image.open(io.BytesIO(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()))
    except Exception as e:
        sat = None
    fig, ax = plt.subplots(1, 3, figsize=(21, 7.4), dpi=80)
    ax[0].imshow(LightSource(315, 35).hillshade(z, vert_exag=8, dx=5, dy=5), cmap="gray")
    ax[0].set_title(f"#{i}  {lat:.5f}, {lon:.5f}  n={c['n']} max {float(c['max_h']):.1f} m  elev {np.nanmin(z):.0f}-{np.nanmax(z):.0f} m  ({2*half:.0f} m wide)")
    lr = L.local_relief(z); ax[1].imshow(lr, cmap="RdBu_r", vmin=-2, vmax=2); ax[1].set_title("local relief +/-2 m")
    for d in m:
        ax[1].add_patch(plt.Circle((d["c"], d["r"]), d["radius_m"] / 5 + 2, fill=False, ec="k", lw=0.8))
        ax[1].text(d["c"] + 4, d["r"] - 4, f"{d['height']:.1f}", fontsize=8)
    if sat is not None: ax[2].imshow(sat); ax[2].set_title("Esri World Imagery (current)")
    for q in ax: q.set_xticks([]); q.set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(outdir, f"c{i:03d}.jpg"), pil_kwargs={"quality": 80}); plt.close(fig)
print("wrote", len(rows))
