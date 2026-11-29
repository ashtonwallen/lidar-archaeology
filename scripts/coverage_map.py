"""Draw INEGI 5 m / 1.5 m elevation-model tile coverage with searched areas and candidate regions."""
import sys, json
import shapefile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.patches import Rectangle
import cartopy.crs as ccrs
import cartopy.feature as cfeature

shp, out = sys.argv[1], sys.argv[2]
r = shapefile.Reader(shp, encoding="utf-8", encodingErrors="replace")
p5, p15, cent = [], [], []
for sr in r.iterShapeRecords():
    pts = sr.shape.points[: sr.shape.parts[1] if len(sr.shape.parts) > 1 else None]
    hi = "1.5" in sr.record["resolucion"]
    (p15 if hi else p5).append(pts)
    b = sr.shape.bbox
    cent.append(((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, hi, sr.record["cve_carta"]))

# Approximate boxes (lon0, lat0, lon1, lat1). Footprints of earlier searches are read off
# press descriptions, not published polygons.
searched = {
    "Inomata 2021 (Tabasco, S. Veracruz)": (-95.6, 17.0, -90.6, 18.7),
    "Stoner (S. Veracruz lowlands)": (-96.6, 17.6, -94.6, 19.3),
    "Bajio block (Substack, null)": (-102.6, 20.0, -100.0, 21.6),
}
candidates = {
    "Sinaloa-Nayarit coast": (-109.6, 21.4, -104.9, 26.2),
    "Huasteca": (-99.6, 21.0, -97.2, 23.6),
    "West Mexico (Jalisco-Nayarit)": (-105.2, 20.2, -103.0, 21.4),
}
stats = {}
for name, (x0, y0, x1, y1) in {**searched, **candidates}.items():
    inside = [c for c in cent if x0 <= c[0] <= x1 and y0 <= c[1] <= y1]
    stats[name] = {"tiles_5m": len(inside), "tiles_1_5m": sum(c[2] for c in inside)}
stats["_total"] = {"tiles_5m": len(cent), "tiles_1_5m": len(p15)}
print(json.dumps(stats, indent=1))

proj = ccrs.PlateCarree()
fig = plt.figure(figsize=(15, 10), dpi=130)
ax = plt.axes(projection=proj)
ax.set_extent([-118.6, -86.2, 14.0, 33.2], proj)
ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f3f1ea")
ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#dfe9ef")
ax.add_collection(PolyCollection(p5, facecolors="#5b8fb9", edgecolors="none", alpha=0.85, transform=proj, zorder=2))
ax.add_collection(PolyCollection(p15, facecolors="#d1495b", edgecolors="none", alpha=0.95, transform=proj, zorder=3))
ax.add_feature(cfeature.STATES.with_scale("50m"), edgecolor="#555", linewidth=0.4, zorder=4)
ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#222", linewidth=0.8, zorder=4)
ax.coastlines("50m", linewidth=0.6, zorder=4)
for name, (x0, y0, x1, y1) in searched.items():
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#222", lw=1.6, ls="--", transform=proj, zorder=5))
    ax.text(x0, y0 - 0.15, name, fontsize=8, va="top", transform=proj, zorder=6)
for name, (x0, y0, x1, y1) in candidates.items():
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#e08e00", lw=2.2, transform=proj, zorder=5))
    ax.text(x0, y1 + 0.12, name, fontsize=9, weight="bold", color="#8a5600", transform=proj, zorder=6)
h = [Rectangle((0, 0), 1, 1, fc="#5b8fb9"), Rectangle((0, 0), 1, 1, fc="#d1495b"),
     Rectangle((0, 0), 1, 1, fill=False, ec="#222", ls="--"), Rectangle((0, 0), 1, 1, fill=False, ec="#e08e00", lw=2)]
ax.legend(h, [f"5 m terrain model tile ({len(p5):,})", f"5 m and 1.5 m tile ({len(p15):,})",
              "already searched (approximate)", "candidate region"], loc="lower left", fontsize=9)
ax.set_title("INEGI high-resolution terrain models, 1:10,000 tile index (downloaded 2026-11-10)", fontsize=12)
fig.savefig(out, bbox_inches="tight")
