"""Side-by-side local-relief views of terrain tiles, to compare lidar against satellite photogrammetry."""
import sys
import numpy as np, rasterio
from scipy.ndimage import uniform_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]; items = [a.split("=", 1) for a in sys.argv[2:]]
fig, axes = plt.subplots(2, len(items), figsize=(6 * len(items), 12), dpi=110)
for j, (label, path) in enumerate(items):
    with rasterio.open(path) as ds:
        z = ds.read(1).astype("float64"); nd = ds.nodata
    bad = ~np.isfinite(z) | (z < -1000) | ((z == nd) if nd is not None else False)
    z[bad] = np.nan
    fill = np.where(np.isnan(z), np.nanmedian(z), z)
    lrm = fill - uniform_filter(fill, 41)            # relief relative to a ~200 m neighbourhood
    lrm[bad] = np.nan
    print(label, z.shape, "elev %.1f..%.1f m" % (np.nanmin(z), np.nanmax(z)), "local relief sd %.2f m" % np.nanstd(lrm))
    axes[0, j].imshow(lrm, cmap="RdBu_r", vmin=-3, vmax=3); axes[0, j].set_title(f"{label}\nwhole tile, local relief +/-3 m", fontsize=10)
    # flattest 400x400 px window (2 km): where low mounds would have to show
    best, by, bx = 1e9, 0, 0
    for y in range(0, z.shape[0] - 400, 100):
        for x in range(0, z.shape[1] - 400, 100):
            w = fill[y:y + 400, x:x + 400]
            if np.isnan(z[y:y + 400, x:x + 400]).mean() < 0.02 and 0.05 < np.ptp(w) < best: best, by, bx = np.ptp(w), y, x
    axes[1, j].imshow(lrm[by:by + 400, bx:bx + 400], cmap="RdBu_r", vmin=-1.5, vmax=1.5); axes[1, j].set_title("flattest 2 km window, +/-1.5 m", fontsize=10)
    for a in axes[:, j]: a.set_xticks([]); a.set_yticks([])
fig.tight_layout(); fig.savefig(out)
