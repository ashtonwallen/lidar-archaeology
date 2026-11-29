"""Classify each tile as lidar or satellite photogrammetry from its product titles, then map it."""
import sys, json
import shapefile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
import cartopy.feature as cfeature

shp, info_path, out_png, out_csv = sys.argv[1:5]
info = {}
with open(info_path, encoding="utf-8") as f:
    for line in f:
        if line.strip():
            d = json.loads(line); info[d["cve"]] = d["items"]

def classify(items):
    if items is None: return "unknown"
    titles = " | ".join(i.get("titulo", "") for i in items).lower()
    if "lidar" in titles: return "lidar"
    if "sensores remotos" in titles: return "photogrammetry"
    return "unknown"

searched = {
    "Inomata 2021 (Tabasco, S. Veracruz)": (-95.6, 17.0, -90.6, 18.7),
    "Stoner (S. Veracruz lowlands)": (-96.6, 17.6, -94.6, 19.3),
    "Bajio block (Substack, null)": (-102.6, 20.0, -100.0, 21.6),
}
candidates = {
    "Sinaloa-Nayarit coast": (-109.0, 21.4, -104.9, 26.2),
    "Huasteca": (-99.6, 21.0, -97.2, 23.6),
    "West Mexico (Jalisco-Nayarit)": (-105.2, 20.2, -103.0, 21.4),
}
polys = {"lidar": [], "photogrammetry": [], "unknown": []}
rows = []
for sr in shapefile.Reader(shp, encoding="utf-8", encodingErrors="replace").iterShapeRecords():
    k = sr.record["cve_carta"]; c = classify(info.get(k))
    pts = sr.shape.points[: sr.shape.parts[1] if len(sr.shape.parts) > 1 else None]
    polys[c].append(pts)
    b = sr.shape.bbox
    eds = sorted({str(i.get("edicion")) for i in (info.get(k) or [])})
    rows.append((k, c, round((b[0] + b[2]) / 2, 4), round((b[1] + b[3]) / 2, 4), "/".join(eds), sr.record["resolucion"]))
with open(out_csv, "w", encoding="utf-8") as f:
    f.write("tile,source,lon,lat,editions,resolutions\n")
    for r in rows: f.write(",".join(map(str, r[:5])) + ',"' + r[5] + '"\n')

stats = {"_total": {c: len(p) for c, p in polys.items()}}
for name, (x0, y0, x1, y1) in {**searched, **candidates}.items():
    ins = [r for r in rows if x0 <= r[2] <= x1 and y0 <= r[3] <= y1]
    stats[name] = {c: sum(1 for r in ins if r[1] == c) for c in polys}
print(json.dumps(stats, indent=1))

proj = ccrs.PlateCarree()
fig = plt.figure(figsize=(15, 10), dpi=130)
ax = plt.axes(projection=proj)
ax.set_extent([-118.6, -86.2, 14.0, 33.2], proj)
ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f3f1ea")
ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#dfe9ef")
col = {"photogrammetry": "#c9c3b5", "unknown": "#8e7cc3", "lidar": "#1f7a5c"}
for c in ("photogrammetry", "unknown", "lidar"):
    ax.add_collection(PolyCollection(polys[c], facecolors=col[c], edgecolors="none", transform=proj, zorder=2))
ax.add_feature(cfeature.STATES.with_scale("50m"), edgecolor="#555", linewidth=0.4, zorder=4)
ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#222", linewidth=0.8, zorder=4)
ax.coastlines("50m", linewidth=0.6, zorder=4)
for name, (x0, y0, x1, y1) in searched.items():
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#222", lw=1.6, ls="--", transform=proj, zorder=5))
    ax.text(x0, y0 - 0.15, name, fontsize=8, va="top", transform=proj, zorder=6)
for name, (x0, y0, x1, y1) in candidates.items():
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#e08e00", lw=2.2, transform=proj, zorder=5))
    ax.text(x0, y1 + 0.12, name, fontsize=9, weight="bold", color="#8a5600", transform=proj, zorder=6)
h = [Rectangle((0, 0), 1, 1, fc=col["lidar"]), Rectangle((0, 0), 1, 1, fc=col["photogrammetry"]), Rectangle((0, 0), 1, 1, fc=col["unknown"]),
     Rectangle((0, 0), 1, 1, fill=False, ec="#222", ls="--"), Rectangle((0, 0), 1, 1, fill=False, ec="#e08e00", lw=2)]
ax.legend(h, [f"lidar-derived 5 m tile ({len(polys['lidar']):,})", f"satellite photogrammetry only ({len(polys['photogrammetry']):,})",
              f"unclassified ({len(polys['unknown']):,})", "already searched (approximate)", "candidate region"], loc="lower left", fontsize=9)
ax.set_title("INEGI 5 m terrain tiles by data source (tile index and product titles, 2026-11-10)", fontsize=12)
fig.savefig(out_png, bbox_inches="tight")
