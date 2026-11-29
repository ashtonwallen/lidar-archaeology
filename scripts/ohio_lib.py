"""Ohio helpers: find the USGS 1 m terrain tile(s) for a spot and read a window straight from the public bucket."""
import json, os, urllib.request, urllib.parse
import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.warp import transform as warp_transform

TNM = "https://tnmaccess.nationalmap.gov/api/v1/products"
_cache = os.path.join(os.path.dirname(__file__), "..", "ohio", "tnm_cache.json")

def tiles_for(lon0, lat0, lon1, lat1):
    key = f"{lon0:.4f},{lat0:.4f},{lon1:.4f},{lat1:.4f}"
    c = json.load(open(_cache)) if os.path.exists(_cache) else {}
    if key not in c:
        q = urllib.parse.urlencode({"datasets": "Digital Elevation Model (DEM) 1 meter", "bbox": key, "max": 50})
        with urllib.request.urlopen(urllib.request.Request(TNM + "?" + q, headers={"User-Agent": "Mozilla/5.0"}), timeout=90) as r:
            items = json.load(r).get("items", [])
        # newest project first, so recent statewide lidar wins over older county flights
        items.sort(key=lambda i: i.get("publicationDate", ""), reverse=True)
        c[key] = [i["downloadURL"] for i in items]
        json.dump(c, open(_cache, "w"))
    return c[key]

def read_spot(lon, lat, half_m, step=1):
    """Square window of terrain (metres, UTM of the tile) centred on lon/lat. step>1 reads a coarser overview."""
    d = half_m / 80000.0
    urls = tiles_for(lon - d, lat - d, lon + d, lat + d)
    best = None
    for u in urls:
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="3"):
            with rasterio.open("/vsicurl/" + u) as ds:
                x, y = warp_transform("EPSG:4326", ds.crs, [lon], [lat]); x, y = x[0], y[0]
                b = (x - half_m, y - half_m, x + half_m, y + half_m)
                if not (ds.bounds.left <= x <= ds.bounds.right and ds.bounds.bottom <= y <= ds.bounds.top): continue
                win = from_bounds(*b, ds.transform)
                n = int(round(2 * half_m / step))
                z = ds.read(1, window=win, out_shape=(n, n), boundless=True, fill_value=np.nan, resampling=rasterio.enums.Resampling.average).astype("float32")
                if ds.nodata is not None: z[z == ds.nodata] = np.nan
                z[z < -1000] = np.nan
                if best is None or np.isfinite(z).mean() > np.isfinite(best[0]).mean(): best = (z, b, ds.crs.to_string(), os.path.basename(u))
                if np.isfinite(z).mean() > 0.98: break
    return best
