"""Scan one USGS 1 m tile (read at 2 m) for rings. Usage: ohio_scan.py tile_url out.csv"""
import sys, csv, time, os
import numpy as np, rasterio
from rasterio.warp import transform as warp_transform
import ohio_rings as R

url, out = sys.argv[1], sys.argv[2]
t0 = time.time()
with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="3"):
    with rasterio.open("/vsicurl/" + url) as ds:
        h, w = ds.height // 2, ds.width // 2
        z = ds.read(1, out_shape=(h, w), resampling=rasterio.enums.Resampling.average).astype("float32")
        if ds.nodata is not None: z[z == ds.nodata] = np.nan
        z[z < -1000] = np.nan
        tr, crs = ds.transform, ds.crs
t1 = time.time()
det = R.detect(z, 2.0, +1) + R.detect(z, 2.0, -1)
xs = [tr.c + (d["c"] + 0.5) * 2 * tr.a for d in det]; ys = [tr.f + (d["r"] + 0.5) * 2 * tr.e for d in det]
lon, lat = warp_transform(crs, "EPSG:4326", xs, ys) if det else ([], [])
name = os.path.basename(url)[8:-4]
with open(out, "w", newline="") as f:
    wtr = csv.writer(f); wtr.writerow(["tile", "lon", "lat", "radius_m", "contrast", "complete", "gap", "noise", "score", "sign"])
    for d, lo, la in zip(det, lon, lat):
        wtr.writerow([name, round(lo, 6), round(la, 6), d["radius_m"], d["contrast"], d["complete"], d["gap"], d["noise"], d["score"], d["sign"]])
print(f"{name}: {z.shape} read {t1-t0:.0f}s detect {time.time()-t1:.0f}s rings {len(det)}; scores {sorted([d['score'] for d in det], reverse=True)[:12]}")
