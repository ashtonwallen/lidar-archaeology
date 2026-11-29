"""Shared helpers: tile index, reading a window with a halo across tiles, relief models, mound detection."""
import os, glob, json
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import transform as warp_transform
from scipy import ndimage as ndi

def tile_index(folder):
    cache = os.path.join(folder, "_index.json")
    # INEGI grids carry no CRS. Default is UTM 14N; a folder can override with a _crs.txt file.
    cf = os.path.join(folder, "_crs.txt")
    default_crs = open(cf).read().strip() if os.path.exists(cf) else "EPSG:32614"
    tifs = sorted(glob.glob(os.path.join(folder, "*.tif")))
    if os.path.exists(cache):
        idx = json.load(open(cache))
        if len(idx) == len(tifs): return idx
    idx = {}
    for t in tifs:
        with rasterio.open(t) as ds:
            idx[os.path.basename(t)[:-4]] = {"path": t, "bounds": list(ds.bounds), "crs": ds.crs.to_string() if ds.crs else default_crs}
    json.dump(idx, open(cache, "w"))
    return idx

def read_box(idx, bounds, crs=None):
    """Elevation array for a projected bounding box, mosaicked from every tile that touches it."""
    x0, y0, x1, y1 = bounds
    hits = [v["path"] for v in idx.values() if (crs is None or v["crs"] == crs)
            and v["bounds"][0] < x1 and v["bounds"][2] > x0 and v["bounds"][1] < y1 and v["bounds"][3] > y0]
    if not hits: return None, None
    srcs = [rasterio.open(h) for h in hits]
    try:
        arr, tr = merge(srcs, bounds=bounds, res=5, nodata=np.nan, dtype="float32")
    finally:
        for s in srcs: s.close()
    z = arr[0]; z[(z < -500) | (z > 9000)] = np.nan
    return z, tr

def fill_nan(z):
    bad = np.isnan(z)
    if not bad.any(): return z, bad
    i = ndi.distance_transform_edt(bad, return_distances=False, return_indices=True)
    return z[tuple(i)], bad

def local_relief(z, sigma=12):
    return z - ndi.gaussian_filter(z, sigma)

DIRS = [(np.cos(a), np.sin(a)) for a in np.linspace(0, 2 * np.pi, 16, endpoint=False)]

def detect_mounds(z, bad, max_r=22, min_h=0.8):
    """Find closed bumps: local highs with lower ground on every side within ~110 m. Units: pixels of 5 m."""
    zs = ndi.gaussian_filter(z, 1.0)
    dog = zs - ndi.gaussian_filter(z, 8.0)
    pk = (dog == ndi.maximum_filter(dog, size=7)) & (dog > 0.3) & ~bad
    slope_bg = np.hypot(*np.gradient(ndi.gaussian_filter(z, 20.0), 5.0))     # broad terrain slope, m/m
    lrm = local_relief(z)
    # Real ground returns carry centimetre-scale noise. Water and gaps under forest are interpolated as flat
    # facets with none, so measure fine texture and require most of the neighbourhood to have it.
    tex = np.abs(z - ndi.uniform_filter(z, 3))
    good = ndi.uniform_filter(((tex > 0.004) & ~bad).astype("float32"), 41)
    ks = np.arange(2, max_r + 1)
    out = []
    H, W = z.shape
    for r, c in zip(*np.nonzero(pk)):
        if r < max_r + 2 or c < max_r + 2 or r >= H - max_r - 2 or c >= W - max_r - 2: continue
        if slope_bg[r, c] > 0.05 or good[r, c] < 0.75: continue
        top = zs[r, c]
        drops, feet = [], []
        for dx, dy in DIRS:
            prof = zs[np.rint(r + dy * ks).astype(int), np.rint(c + dx * ks).astype(int)]
            run = np.minimum.accumulate(prof)
            d = top - run[-1]
            drops.append(d)
            feet.append(ks[np.argmax(top - run >= 0.8 * d)] if d > 0 else max_r)
        drops = np.array(drops); feet = np.array(feet, dtype=float)
        h = float(np.median(drops))
        if h < min_h or drops.min() < max(0.3, 0.35 * h): continue
        rad = float(np.median(feet)) * 5
        if rad < 10 or rad > 80: continue
        win = lrm[r - 16:r + 17, c - 16:c + 17]
        out.append({"r": int(r), "c": int(c), "height": round(h, 2), "min_drop": round(float(drops.min()), 2),
                    "radius_m": rad, "foot_cv": round(float(feet.std() / feet.mean()), 2),
                    "pit_near": round(float(win.min()), 2), "bg_slope": round(float(slope_bg[r, c]), 3), "good": round(float(good[r, c]), 2)})
    return out

def to_lonlat(crs, xs, ys):
    lon, lat = warp_transform(crs, "EPSG:4326", list(xs), list(ys))
    return lon, lat

def from_lonlat(crs, lon, lat):
    x, y = warp_transform("EPSG:4326", crs, [lon], [lat])
    return x[0], y[0]
