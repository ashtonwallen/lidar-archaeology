"""Cut the French segments out of the full Itiner-e file and save them in
Lambert-93 (EPSG:2154) metres as roman/data/itinere_fr.json. Also test one
lidar tile from the IGN service."""
import io
import json
import sys
from pathlib import Path

import numpy as np
import requests
import tifffile
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent.parent / "roman"
src = ROOT / "data" / "itinere_roads.geojson"
tr = Transformer.from_crs(3395, 2154, always_xy=True)
tl = Transformer.from_crs(3395, 4326, always_xy=True)

gj = json.loads(src.read_text(encoding="utf-8"))
print("features", len(gj["features"]))
out = []
from collections import Counter
cnt, km = Counter(), Counter()
for i, f in enumerate(gj["features"]):
    g = f["geometry"]
    if not g:
        continue
    parts = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
    p0 = np.asarray(parts[0], float)[:, :2]
    lon, lat = tl.transform(p0[0, 0], p0[0, 1])
    if not (-5.2 < lon < 8.3 and 42.3 < lat < 51.1):
        continue
    pr = f["properties"]
    for j, p in enumerate(parts):
        p = np.asarray(p, float)[:, :2]
        x, y = tr.transform(p[:, 0], p[:, 1])
        xy = np.column_stack([x, y])
        ln = float(np.hypot(*np.diff(xy, axis=0).T).sum())
        out.append({"fid": i, "part": j, "name": pr.get("Name"), "type": pr.get("Type"),
                    "cert": pr.get("Segment_s"), "cite": pr.get("Citation"),
                    "bib": pr.get("Bibliograp"), "desc": pr.get("Descriptio"),
                    "len": ln, "xy": np.round(xy, 1).tolist()})
        cnt[pr.get("Segment_s")] += 1
        km[pr.get("Segment_s")] += ln / 1000
(ROOT / "data" / "itinere_fr.json").write_text(json.dumps(out), encoding="utf-8")
print("box segments", len(out))
for k in cnt:
    print(f"  {k}: {cnt[k]} segs, {km[k]:.0f} km")
print("citations:", Counter(o["cite"] for o in out).most_common(12))

if len(sys.argv) > 2:
    e, n = float(sys.argv[1]), float(sys.argv[2])
    url = "https://data.geopf.fr/wms-r"
    params = dict(SERVICE="WMS", VERSION="1.3.0", REQUEST="GetMap", STYLES="",
                  LAYERS="IGNF_LIDAR-HD_MNT_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93",
                  FORMAT="image/geotiff", CRS="EPSG:2154",
                  BBOX=f"{e},{n},{e + 1000},{n + 1000}", WIDTH=1000, HEIGHT=1000)
    r = requests.get(url, params=params, timeout=120)
    print(r.status_code, r.headers.get("content-type"), len(r.content))
    if r.content[:2] in (b"II", b"MM"):
        a = tifffile.imread(io.BytesIO(r.content))
        print(a.shape, a.dtype, float(np.nanmin(a)), float(np.nanmax(a)),
              "rough", float(np.abs(np.diff(a.astype(float), axis=1)).mean()))
    else:
        print(r.content[:300])
