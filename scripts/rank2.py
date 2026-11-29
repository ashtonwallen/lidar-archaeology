"""Second-pass ranking with vegetation, pond, seam and shape filters. Usage: rank2.py detections_ctx.csv clusters.csv singles.csv"""
import sys, csv
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

rows = list(csv.DictReader(open(sys.argv[1])))
# neighbouring tiles overlap, so the same bump can appear twice: keep the copy farthest from its tile edge
best = {}
for r in rows:
    k = (round(float(r["x"]) / 10), round(float(r["y"]) / 10))
    if k not in best or float(r["edge_m"]) > float(best[k]["edge_m"]): best[k] = r
rows = list(best.values())
num = ("x", "y", "height", "radius_m", "pit_near", "lon", "lat", "foot_cv", "elev", "bg_slope", "edge_m")
why = {}
def drop(k): why[k] = why.get(k, 0) + 1; return False
def ok(r):
    for k in num: r[k] = float(r[k])
    if r["veg_ring"] == "": return drop("no surface model")
    for k in ("veg_ring", "veg_ring_share", "veg_on"): r[k] = float(r[k])
    if r["edge_m"] < 40: return drop("on a tile seam")
    if r["veg_ring_share"] > 0.35 or r["veg_ring"] > 1.0: return drop("in forest or brush")
    if int(r["sink_px"]) >= 15: return drop("beside a closed basin (pond dam, quarry)")
    if not 1.2 <= r["height"] <= 15: return drop("too low or too tall")
    if r["radius_m"] < 15: return drop("too narrow")
    if r["foot_cv"] > 0.6: return drop("irregular outline")
    if r["bg_slope"] > 0.03: return drop("on sloping ground")
    return True
keep = [r for r in rows if ok(r)]
print(len(rows), "detections ->", len(keep), "kept"); [print("  dropped", v, k) for k, v in sorted(why.items(), key=lambda t: -t[1])]
allxy = np.array([[float(r["x"]), float(r["y"])] for r in rows]); alltree = cKDTree(allxy)
xy = np.array([[r["x"], r["y"]] for r in keep])
pairs = cKDTree(xy).query_pairs(200, output_type="ndarray")
n = len(keep)
_, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)
cl, singles = [], []
for l in np.unique(lab):
    ii = np.nonzero(lab == l)[0]; m = [keep[i] for i in ii]; p = xy[ii]; hs = np.array([r["height"] for r in m])
    cen = p.mean(axis=0); span = float(np.ptp(p, axis=0).max()) if len(m) > 1 else 0.0
    base = {"lon": round(float(np.mean([r["lon"] for r in m])), 5), "lat": round(float(np.mean([r["lat"] for r in m])), 5),
            "elev": round(float(np.mean([r["elev"] for r in m])), 1), "tile": m[0]["tile"], "n": len(m),
            "max_h": round(hs.max(), 2), "span_m": round(span)}
    around = len(alltree.query_ball_point(cen, 2000)) - len(m)
    base["raw_bumps_2km"] = around
    if len(m) < 3:
        if hs.max() >= 3 and max(r["radius_m"] for r in m) >= 20:
            base["score"] = round(float(hs.max() / np.log(around + 3)), 2); singles.append(base)
        continue
    if len(m) > 45 or span > 1000: continue
    if len(m) >= 4:
        ev = np.linalg.eigvalsh(np.cov((p - cen).T))
        if ev[0] / max(ev[1], 1e-9) < 0.12: continue                       # strung along a line
        d = np.hypot(*(p - cen).T)
        if len(m) >= 5 and d.std() / d.mean() < 0.25 and d.min() > 0.4 * d.mean(): continue   # ring around an empty middle
    base["score"] = round(float(hs.sum() ** 0.5 * len(m) ** 0.5 / np.log(around + 3)), 2)
    cl.append(base)
for name, data in ((sys.argv[2], cl), (sys.argv[3], singles)):
    data.sort(key=lambda c: -c["score"])
    with open(name, "w", newline="") as f:
        w = csv.DictWriter(f, list(data[0])); w.writeheader(); w.writerows(data)
    print(len(data), "->", name); [print("  ", c) for c in data[:12]]
