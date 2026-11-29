"""Run the ring detector around a spot and draw the result. Usage: ohio_ring_test.py out.jpg lon lat half_m label"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import ohio_lib as O, ohio_rings as R
out, lon, lat, half, label = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
z, b, crs, name = O.read_spot(lon, lat, half, 2)
det = R.detect(z, 2.0, +1) + R.detect(z, 2.0, -1)
fig, ax = plt.subplots(figsize=(10, 10), dpi=90)
ax.imshow(R.band(z, 2.0), cmap="RdBu_r", vmin=-0.3, vmax=0.3)
det = sorted(det, key=lambda d: -d["score"])[:20]
for d in det:
    ax.add_patch(plt.Circle((d["c"], d["r"]), d["radius_m"] / 2, fill=False, ec="k" if d["sign"] > 0 else "lime", lw=1.5))
    ax.text(d["c"], d["r"], f"{d['score']:.0f}", fontsize=9, ha="center")
    print(label, d)
ax.set_title(f"{label}: {len(det)} rings (black = bank, green = ditch), {2*half:.0f} m wide"); ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(); fig.savefig(out, pil_kwargs={"quality": 82})
