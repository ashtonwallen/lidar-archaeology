"""Re-rank clusters for site-like groups: compact, a handful to a few dozen mounds, standing out from quiet surroundings.
Usage: rank.py detections.csv ranked.csv"""
import sys, csv
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

rows = list(csv.DictReader(open(sys.argv[1])))
for r in rows:
    for k in ("x", "y", "height", "radius_m", "pit_near", "lon", "lat", "foot_cv", "elev", "bg_slope"): r[k] = float(r[k])
allxy = np.array([[r["x"], r["y"]] for r in rows]); alltree = cKDTree(allxy)
keep = [r for r in rows if r["pit_near"] > -max(1.0, 0.8 * r["height"]) and r["height"] <= 15 and r["bg_slope"] <= 0.03]
xy = np.array([[r["x"], r["y"]] for r in keep])
pairs = cKDTree(xy).query_pairs(150, output_type="ndarray")
n = len(keep)
_, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)
out = []
for l in np.unique(lab):
    ii = np.nonzero(lab == l)[0]
    if not 4 <= len(ii) <= 45: continue
    m = [keep[i] for i in ii]; p = xy[ii]; hs = np.array([r["height"] for r in m])
    span = float(np.ptp(p, axis=0).max())
    if span > 900 or hs.max() < 1.8: continue
    ev = np.linalg.eigvalsh(np.cov((p - p.mean(axis=0)).T))
    if ev[0] / max(ev[1], 1e-9) < 0.06: continue                                # bumps strung along a line: levee, dam, road
    cen = p.mean(axis=0)
    around = len(alltree.query_ball_point(cen, 3000)) - len(alltree.query_ball_point(cen, max(span, 300)))
    bg = around / (np.pi * 9 - np.pi * (max(span, 300) / 1000) ** 2)          # other bumps per km2 in the surrounding 3 km
    dens = len(m) / max(np.pi * (span / 2000 + 0.1) ** 2, 0.05)
    out.append({"n": len(m), "max_h": round(hs.max(), 2), "med_h": round(float(np.median(hs)), 2), "span_m": round(span),
                "lon": round(float(np.mean([r["lon"] for r in m])), 5), "lat": round(float(np.mean([r["lat"] for r in m])), 5),
                "elev": round(float(np.mean([r["elev"] for r in m])), 1), "bg_per_km2": round(bg, 2),
                "contrast": round(dens / (bg + 0.5), 1), "tile": m[0]["tile"],
                "score": round(float(np.log1p(dens / (bg + 0.5)) * hs.sum() ** 0.5), 2)})
out.sort(key=lambda c: -c["score"])
with open(sys.argv[2], "w", newline="") as f:
    w = csv.DictWriter(f, list(out[0])); w.writeheader(); w.writerows(out)
print(len(keep), "bumps kept;", len(out), "site-like clusters")
for c in out[:30]: print(c["n"], c["max_h"], c["span_m"], c["lat"], c["lon"], "elev", c["elev"], "bg", c["bg_per_km2"], "score", c["score"])
