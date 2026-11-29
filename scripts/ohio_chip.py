"""Review chip for one spot: hillshade, fine local relief, satellite. Usage: ohio_chip.py out.jpg lon lat half_m label [step]"""
import sys, io, urllib.request
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from scipy import ndimage as ndi
from PIL import Image
from rasterio.warp import transform as warp_transform
import ohio_lib as O

out, lon, lat, half, label = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
step = int(sys.argv[6]) if len(sys.argv) > 6 else 1
z, b, crs, name = O.read_spot(lon, lat, half, step)
bad = np.isnan(z); zf = np.where(bad, np.nanmedian(z), z)
lrm = zf - ndi.gaussian_filter(zf, 12 / step); lrm = ndi.gaussian_filter(lrm, 1.0); lrm[bad] = np.nan
lo, la = warp_transform(crs, "EPSG:4326", [b[0], b[2]], [b[1], b[3]])
url = ("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export?"
       f"bbox={lo[0]},{la[0]},{lo[1]},{la[1]}&bboxSR=4326&imageSR={crs.split(':')[1]}&size=800,800&format=jpg&f=image")
try: sat = Image.open(io.BytesIO(urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=60).read()))
except Exception: sat = None
fig, ax = plt.subplots(1, 3, figsize=(21, 7.4), dpi=80)
ax[0].imshow(LightSource(315, 25).hillshade(zf, vert_exag=12, dx=step, dy=step), cmap="gray"); ax[0].set_title(f"{label}  hillshade x12  {2*half:.0f} m wide  ({name[:28]})")
ax[1].imshow(lrm, cmap="RdBu_r", vmin=-0.35, vmax=0.35); ax[1].set_title("local relief +/-0.35 m (12 m scale)")
if sat is not None: ax[2].imshow(sat); ax[2].set_title("Esri World Imagery")
for q in ax: q.set_xticks([]); q.set_yticks([])
fig.tight_layout(); fig.savefig(out, pil_kwargs={"quality": 82}); print("ok", z.shape, name, "relief sd %.2f" % np.nanstd(lrm))
