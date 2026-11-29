"""Add vegetation and tile-edge context to each detection. Usage: add_context.py dtm_folder dsm_folder detections.csv out.csv"""
import sys, csv
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import lidarlib as L
from skimage.morphology import reconstruction

HALO = 110
yy, xx = np.mgrid[-20:21, -20:21]; DIST = np.hypot(yy, xx)
RING = (DIST >= 5) & (DIST <= 20)          # 25-100 m around the bump

def work(args):
    dtm, dsm, key, rows = args
    it = L.tile_index(dtm)[key]; b = it["bounds"]
    box = (b[0] - HALO, b[1] - HALO, b[2] + HALO, b[3] + HALO)
    z, tr = L.read_box(L.tile_index(dtm), box, it["crs"])
    s, _ = L.read_box(L.tile_index(dsm), box, it["crs"])
    # Closed depressions: fill every basin to its spill level and measure how much water it would hold.
    zf, _ = L.fill_nan(z.copy())
    seed = zf.copy(); seed[1:-1, 1:-1] = zf.max()
    sink = reconstruction(seed, zf, method="erosion") - zf
    for r in rows:
        x, y = float(r["x"]), float(r["y"])
        c0 = int((x - tr.c) / tr.a); r0 = int((y - tr.f) / tr.e)
        w = sink[max(r0 - 14, 0):r0 + 15, max(c0 - 14, 0):c0 + 15]
        r["sink_px"] = int((w > 0.5).sum()); r["sink_depth"] = round(float(w.max()), 2) if w.size else 0
        r["edge_m"] = round(min(x - b[0], b[2] - x, y - b[1], b[3] - y), 1)
        r["veg_ring"] = r["veg_ring_share"] = r["veg_on"] = ""
        if s is None or z is None or s.shape != z.shape: continue
        c = int((x - tr.c) / tr.a); rr = int((y - tr.f) / tr.e)
        if rr < 20 or c < 20 or rr >= z.shape[0] - 20 or c >= z.shape[1] - 20: continue
        v = (s - z)[rr - 20:rr + 21, c - 20:c + 21]
        ring = v[RING]; ring = ring[np.isfinite(ring)]
        on = v[DIST <= max(2, float(r["radius_m"]) / 5)]; on = on[np.isfinite(on)]
        if len(ring) < 200 or len(on) == 0: continue
        r["veg_ring"] = round(float(np.median(ring)), 2); r["veg_ring_share"] = round(float((ring > 1.5).mean()), 2)
        r["veg_on"] = round(float(np.median(on)), 2)
    return rows

if __name__ == "__main__":
    dtm, dsm, src, out = sys.argv[1:5]
    by = defaultdict(list)
    for r in csv.DictReader(open(src)): by[r["tile"]].append(r)
    have = set(L.tile_index(dsm)); n = 0
    with open(out, "w", newline="") as f, ProcessPoolExecutor(4) as ex:
        w = None
        for rows in ex.map(work, [(dtm, dsm, k, v) for k, v in by.items()], chunksize=4):
            if not rows: continue
            if w is None: w = csv.DictWriter(f, list(rows[0])); w.writeheader()
            w.writerows(rows); n += len(rows)
    print("wrote", n, "rows;", sum(k not in have for k in by), "tiles had no surface model")
