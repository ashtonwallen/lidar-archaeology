"""Group detections into clusters and rank them. Usage: cluster.py detections.csv clusters.csv"""
import sys, csv
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows:
    for k in ("x", "y", "height", "radius_m", "pit_near", "lon", "lat", "foot_cv", "elev"): r[k] = float(r[k])
# spoil heaps and dam ends sit beside a dug pit: drop bumps with a pit deeper than their own height nearby
keep = [r for r in rows if r["pit_near"] > -max(1.0, 0.8 * r["height"])]
xy = np.array([[r["x"], r["y"]] for r in keep])
pairs = cKDTree(xy).query_pairs(200, output_type="ndarray")
n = len(keep)
_, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)
out = []
for l in np.unique(lab):
    m = [keep[i] for i in np.nonzero(lab == l)[0]]
    hs = np.array([r["height"] for r in m]); p = np.array([[r["x"], r["y"]] for r in m])
    span = float(np.ptp(p, axis=0).max()) if len(m) > 1 else 0.0
    out.append({"n": len(m), "max_h": hs.max(), "sum_h": round(hs.sum(), 1), "span_m": round(span),
                "lon": round(np.mean([r["lon"] for r in m]), 5), "lat": round(np.mean([r["lat"] for r in m]), 5),
                "elev": round(np.mean([r["elev"] for r in m]), 1), "tile": m[0]["tile"],
                "score": round(float(hs.sum() * min(len(m), 12) ** 0.5), 1)})
out.sort(key=lambda c: -c["score"])
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
print(len(rows), "detections,", len(keep), "kept,", len(out), "clusters;", sum(c["n"] >= 4 for c in out), "with 4+ mounds")
for c in out[:25]: print(c)
