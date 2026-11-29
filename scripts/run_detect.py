"""Run mound detection over every tile in a folder (with a halo from neighbours). Usage: run_detect.py folder out.csv"""
import sys, csv, os
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import lidarlib as L

HALO = 125  # metres

def work(args):
    folder, key = args
    idx = L.tile_index(folder); v = idx[key]; b = v["bounds"]
    z, tr = L.read_box(idx, (b[0] - HALO, b[1] - HALO, b[2] + HALO, b[3] + HALO), v["crs"])
    if z is None or np.isfinite(z).mean() < 0.05: return []
    z, bad = L.fill_nan(z)
    rows = []
    for d in L.detect_mounds(z, bad):
        x = tr.c + (d["c"] + 0.5) * tr.a; y = tr.f + (d["r"] + 0.5) * tr.e
        if not (b[0] <= x < b[2] and b[1] <= y < b[3]): continue
        d.update(tile=key, x=round(x, 1), y=round(y, 1), elev=round(float(z[d["r"], d["c"]]), 1)); rows.append(d)
    if rows:
        lon, lat = L.to_lonlat(v["crs"], [r["x"] for r in rows], [r["y"] for r in rows])
        for r, lo, la in zip(rows, lon, lat): r["lon"] = round(lo, 6); r["lat"] = round(la, 6)
    return rows

if __name__ == "__main__":
    folder, out = sys.argv[1], sys.argv[2]
    keys = sorted(L.tile_index(folder))
    cols = ["tile", "lon", "lat", "x", "y", "elev", "height", "min_drop", "radius_m", "foot_cv", "pit_near", "bg_slope"]
    n = 0
    with open(out, "w", newline="") as f, ProcessPoolExecutor(4) as ex:
        w = csv.DictWriter(f, cols, extrasaction="ignore"); w.writeheader()
        for i, rows in enumerate(ex.map(work, [(folder, k) for k in keys], chunksize=4), 1):
            w.writerows(rows); n += len(rows)
            if i % 100 == 0: print(i, "tiles,", n, "detections", flush=True)
    print("done:", len(keys), "tiles,", n, "detections")
