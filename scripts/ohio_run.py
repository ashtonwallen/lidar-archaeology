"""Scan every USGS 1 m tile in a lon/lat box for rings. Resumable, four low-priority workers.
Usage: ohio_run.py lon0 lat0 lon1 lat1 outdir"""
import sys, os, csv, io, json, re, time, urllib.request, urllib.parse
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np

TNM = "https://tnmaccess.nationalmap.gov/api/v1/products"
NLCD = ("https://www.mrlc.gov/geoserver/mrlc_download/NLCD_2021_Land_Cover_L48/wcs?service=WCS&version=2.0.1&request=GetCoverage"
        "&coverageId=NLCD_2021_Land_Cover_L48&subset=X({:.0f},{:.0f})&subset=Y({:.0f},{:.0f})&format=image/tiff")

def tile_list(box):
    items, off = [], 0
    while True:
        q = urllib.parse.urlencode({"datasets": "Digital Elevation Model (DEM) 1 meter", "bbox": ",".join(map(str, box)), "max": 100, "offset": off})
        with urllib.request.urlopen(urllib.request.Request(TNM + "?" + q, headers={"User-Agent": "Mozilla/5.0"}), timeout=120) as r:
            d = json.load(r)
        items += d.get("items", []); off += 100
        if off >= d.get("total", 0) or not d.get("items"): break
    best = {}
    for i in items:
        m = re.search(r"_(\d+_x\d+y\d+)_", i["downloadURL"])
        if m and (m[1] not in best or i.get("publicationDate", "") > best[m[1]][0]): best[m[1]] = (i.get("publicationDate", ""), i["downloadURL"])
    return {k: v[1] for k, v in best.items()}

def low_priority():
    try:
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x00004000)   # below normal
    except Exception: pass

def scan(key, url, out):
    import rasterio
    from rasterio.warp import transform as wt, transform_bounds
    import ohio_rings as R
    t0 = time.time()
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="5"):
        with rasterio.open("/vsicurl/" + url) as ds:
            z = ds.read(1, out_shape=(ds.height // 2, ds.width // 2), resampling=rasterio.enums.Resampling.average).astype("float32")
            if ds.nodata is not None: z[z == ds.nodata] = np.nan
            z[z < -1000] = np.nan
            tr, crs, bounds = ds.transform, ds.crs, ds.bounds
    det = R.detect(z, 2.0, +1) + R.detect(z, 2.0, -1)
    rows = []
    if det:
        xs = [tr.c + (d["c"] + 0.5) * 2 * tr.a for d in det]; ys = [tr.f + (d["r"] + 0.5) * 2 * tr.e for d in det]
        lon, lat = wt(crs, "EPSG:4326", xs, ys)
        lc = None
        try:   # land cover for the tile: flags rings on developed land or water
            b = transform_bounds(crs, "EPSG:5070", *bounds)
            blob = urllib.request.urlopen(urllib.request.Request(NLCD.format(b[0] - 300, b[2] + 300, b[1] - 300, b[3] + 300), headers={"User-Agent": "Mozilla/5.0"}), timeout=120).read()
            with rasterio.MemoryFile(blob) as mf, mf.open() as n:
                lc = n.read(1); ltr = n.transform
            ax, ay = wt(crs, "EPSG:5070", xs, ys)
        except Exception: pass
        for i, d in enumerate(det):
            dev = opn = wat = ""
            if lc is not None:
                c0 = int((ax[i] - ltr.c) / ltr.a); r0 = int((ay[i] - ltr.f) / ltr.e); k = int(d["radius_m"] / 30) + 2
                w = lc[max(r0 - k, 0):r0 + k + 1, max(c0 - k, 0):c0 + k + 1]
                if w.size:
                    dev = round(float(np.isin(w, (22, 23, 24)).mean()), 2); opn = round(float((w == 21).mean()), 2); wat = round(float(np.isin(w, (11, 90, 95)).mean()), 2)
            edge = min(d["c"], d["r"], z.shape[1] - d["c"], z.shape[0] - d["r"]) * 2
            rows.append([key, round(lon[i], 6), round(lat[i], 6), d["radius_m"], d["contrast"], d["complete"], d["gap"], d["noise"], d["score"], d["sign"], dev, opn, wat, int(edge)])
    tmp = out + ".part"
    with open(tmp, "w", newline="") as f:
        wr = csv.writer(f); wr.writerow(["tile", "lon", "lat", "radius_m", "contrast", "complete", "gap", "noise", "score", "sign", "developed", "dev_open", "water", "edge_m"]); wr.writerows(rows)
    os.replace(tmp, out)
    return key, len(rows), time.time() - t0

if __name__ == "__main__":
    box = list(map(float, sys.argv[1:5])); outdir = sys.argv[5]; os.makedirs(outdir, exist_ok=True)
    tiles = tile_list(box)
    todo = {k: u for k, u in tiles.items() if not os.path.exists(os.path.join(outdir, k + ".csv"))}
    print(len(tiles), "tiles in box,", len(todo), "to scan", flush=True)
    done = fails = 0; t0 = time.time()
    with ProcessPoolExecutor(4, initializer=low_priority) as ex:
        futs = {ex.submit(scan, k, u, os.path.join(outdir, k + ".csv")): k for k, u in todo.items()}
        for f in as_completed(futs):
            try:
                k, n, dt = f.result(); done += 1
                if done % 10 == 0: print(f"{done}/{len(todo)} done, last {k}: {n} rings in {dt:.0f}s, elapsed {(time.time()-t0)/60:.0f} min", flush=True)
            except Exception as e:
                fails += 1; print("FAIL", futs[f], repr(e)[:200], flush=True)
    print(f"finished: {done} scanned, {fails} failed, {(time.time()-t0)/60:.0f} min", flush=True)
