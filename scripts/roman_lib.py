"""Roman road hunt: shared helpers.

Lidar: Environment Agency LIDAR Composite DTM 1 m (England), read by WCS in
British National Grid (EPSG:27700). Tiles are cached under roman/cache.
Roads: Itiner-e 2024 Britain subset with the OSGB36 datum fix applied
(roman/data/itinere_gb_corrected.geojson).
"""
from __future__ import annotations

import io
import json
import logging
import os
import time
from pathlib import Path

import numpy as np
import requests
import tifffile
from pyproj import Transformer
from scipy import ndimage as ndi

logging.getLogger("tifffile").setLevel(logging.ERROR)
ROOT = Path(__file__).resolve().parent.parent / "roman"
REGION = os.environ.get("ROMAN_REGION", "gb")  # "gb" or "fr"
FR = REGION == "fr"
CACHE = ROOT / ("cache_fr" if FR else "cache")
OUT = ROOT / ("out_fr" if FR else "out")
EPSG = 2154 if FR else 27700  # Lambert-93 for France, National Grid for Britain
FR_WMS = "https://data.geopf.fr/wms-r"
FR_DTM = "IGNF_LIDAR-HD_MNT_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93"
FR_CHM = "IGNF_LIDAR-HD_MNH_ELEVATION.ELEVATIONGRIDCOVERAGE.LAMB93"
WCS = "https://environment.data.gov.uk/spatialdata/lidar-composite-digital-terrain-model-dtm-1m/wcs"
COV = "13787b9a-26a4-4775-8523-806d13af58fc__Lidar_Composite_Elevation_DTM_1m"
TILE = 1000  # metres; cache unit

_to_bng = Transformer.from_crs(4326, EPSG, always_xy=True)
_to_ll = Transformer.from_crs(EPSG, 4326, always_xy=True)


def to_bng(lon, lat):
    return _to_bng.transform(lon, lat)


def to_ll(e, n):
    return _to_ll.transform(e, n)


def _fetch_tile(e0: int, n0: int) -> np.ndarray:
    """One 1 km tile, 1 m cells, row 0 = north. NaN where no data."""
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{e0}_{n0}.npy"
    if f.exists():
        return np.load(f)
    if FR:
        a = _fetch_fr(FR_DTM, e0, n0, TILE)
        if a is not None:
            np.save(f, a)
            return a
        return np.full((TILE, TILE), np.nan, "float32")
    params = [
        ("service", "WCS"), ("version", "2.0.1"), ("request", "GetCoverage"),
        ("CoverageId", COV), ("format", "image/tiff"),
        ("subset", f"E({e0},{e0 + TILE})"), ("subset", f"N({n0},{n0 + TILE})"),
    ]
    last = None
    for attempt in range(4):
        try:
            r = requests.get(WCS, params=params, timeout=120)
            if r.status_code == 200 and r.content[:2] in (b"II", b"MM"):
                a = tifffile.imread(io.BytesIO(r.content)).astype("float32")
                if a.ndim == 3:
                    a = a[..., 0]
                a[(a < -100) | (a > 2000)] = np.nan
                if a.shape != (TILE, TILE):
                    b = np.full((TILE, TILE), np.nan, "float32")
                    h, w = min(TILE, a.shape[0]), min(TILE, a.shape[1])
                    b[:h, :w] = a[:h, :w]
                    a = b
                np.save(f, a)
                time.sleep(2.5)  # stay under the service's rate limit
                return a
            last = f"{r.status_code} {r.content[:120]!r}"
            if r.status_code == 429:  # rate limited: back off, never cache
                time.sleep(45 * (attempt + 1))
                continue
            if r.status_code in (400, 404):
                break
        except requests.RequestException as ex:  # network hiccup: retry
            last = repr(ex)
        time.sleep(2 + 3 * attempt)
    print(f"  tile {e0},{n0} failed: {last}")
    a = np.full((TILE, TILE), np.nan, "float32")
    if last and last.startswith(("400", "404")):
        np.save(f, a)  # genuinely no coverage
    return a


def _fetch_fr(layer, e0, n0, px):
    """One 1 km square from the IGN LiDAR HD map service, px cells a side.
    Returns None when the service fails (so nothing wrong gets cached)."""
    params = dict(SERVICE="WMS", VERSION="1.3.0", REQUEST="GetMap", STYLES="",
                  LAYERS=layer, FORMAT="image/geotiff", CRS="EPSG:2154",
                  BBOX=f"{e0},{n0},{e0 + TILE},{n0 + TILE}", WIDTH=px, HEIGHT=px)
    last = None
    for attempt in range(4):
        try:
            r = requests.get(FR_WMS, params=params, timeout=120)
            if r.status_code == 200 and r.content[:2] in (b"II", b"MM"):
                a = tifffile.imread(io.BytesIO(r.content)).astype("float32")
                if a.ndim == 3:
                    a = a[..., 0]
                a[(a < -500) | (a > 5000)] = np.nan
                time.sleep(0.5)
                return a
            last = f"{r.status_code} {r.content[:120]!r}"
            if r.status_code == 429:
                time.sleep(45 * (attempt + 1))
                continue
        except requests.RequestException as ex:
            last = repr(ex)
        time.sleep(2 + 3 * attempt)
    print(f"  tile {e0},{n0} failed: {last}")
    return None


def thin_veg(e_org, n_top, shape, buf=6):
    """France only. True on thin strips of tall vegetation (hedges, tree
    lines, roadside trees), from the lidar canopy-height layer. Woods wider
    than about 40 m are left alone, since old roads survive best under trees."""
    h, w = shape
    e0 = int(np.floor(e_org / TILE) * TILE); n1 = int(np.ceil(n_top / TILE) * TILE)
    e1 = int(np.ceil((e_org + w) / TILE) * TILE); n0 = int(np.floor((n_top - h) / TILE) * TILE)
    P = 500  # 2 m cells
    big = np.zeros(((n1 - n0) // 2, (e1 - e0) // 2), "float32")
    for e in range(e0, e1, TILE):
        for n in range(n0, n1, TILE):
            f = CACHE / f"chm_{e}_{n}.npy"
            if f.exists():
                t = np.load(f)
            else:
                t = _fetch_fr(FR_CHM, e, n, P)
                if t is None:
                    t = np.zeros((P, P), "float32")
                else:
                    t = np.nan_to_num(t, nan=0).astype("float16")
                    np.save(f, t)
            r = (n1 - n - TILE) // 2
            big[r:r + P, (e - e0) // 2:(e - e0) // 2 + P] = t
    veg = big > 1.5
    yy, xx = np.ogrid[-10:11, -10:11]
    disk = (yy * yy + xx * xx) <= 100  # 20 m radius at 2 m cells
    wood = ndi.binary_dilation(ndi.binary_erosion(veg, disk), disk)
    thin = ndi.binary_dilation(veg & ~wood, iterations=max(1, buf // 2))
    full = np.repeat(np.repeat(thin, 2, 0), 2, 1)
    r0, c0 = int(n1 - n_top), int(e_org - e0)
    return full[r0:r0 + h, c0:c0 + w]


def dtm(e_min, n_min, e_max, n_max):
    """Mosaic for a bbox. Returns (array, e_origin, n_top): cell [r,c] is at
    easting e_origin+c+0.5, northing n_top-r-0.5."""
    e0 = int(np.floor(e_min / TILE) * TILE)
    n0 = int(np.floor(n_min / TILE) * TILE)
    e1 = int(np.ceil(e_max / TILE) * TILE)
    n1 = int(np.ceil(n_max / TILE) * TILE)
    out = np.full((n1 - n0, e1 - e0), np.nan, "float32")
    for e in range(e0, e1, TILE):
        for n in range(n0, n1, TILE):
            t = _fetch_tile(e, n)
            r = n1 - n - TILE
            out[r:r + TILE, e - e0:e - e0 + TILE] = t
    # crop to the requested box (whole metres)
    c0, c1 = int(e_min - e0), int(np.ceil(e_max - e0))
    r0, r1 = int(n1 - np.ceil(n_max)), int(n1 - n_min)
    return out[r0:r1, c0:c1], e0 + c0, n1 - r0


def sample(arr, e_org, n_top, e, n):
    """Bilinear sample at BNG points (arrays)."""
    c = np.asarray(e) - e_org - 0.5
    r = n_top - np.asarray(n) - 0.5
    filled = np.where(np.isnan(arr), 0, arr)
    v = ndi.map_coordinates(filled, [r, c], order=1, mode="nearest")
    m = ndi.map_coordinates(np.isnan(arr).astype("float32"), [r, c], order=1, mode="nearest")
    v[m > 0.01] = np.nan
    return v


def hillshade(z, az=315.0, alt=35.0, zf=3.0):
    gy, gx = np.gradient(np.nan_to_num(z, nan=np.nanmedian(z)))
    slope = np.arctan(zf * np.hypot(gx, gy))
    aspect = np.arctan2(gy, -gx)
    a, h = np.radians(360 - az + 90), np.radians(alt)
    s = np.sin(h) * np.cos(slope) + np.cos(h) * np.sin(slope) * np.cos(a - aspect)
    return np.clip(s, 0, 1)


def local_relief(z, sigma=12.0):
    """Elevation minus a smoothed copy: small bumps and ditches stand out."""
    zz = np.nan_to_num(z, nan=float(np.nanmedian(z)))
    return zz - ndi.gaussian_filter(zz, sigma)


def roads():
    """List of dicts: props + 'xy' (N,2 array in BNG metres) per line part."""
    if FR:
        res = json.loads((ROOT / "data" / "itinere_fr.json").read_text(encoding="utf-8"))
        for r in res:
            r["xy"] = np.asarray(r["xy"], float)
        return res
    gj = json.loads((ROOT / "data" / "itinere_gb_corrected.geojson").read_text(encoding="utf-8"))
    res = []
    for i, f in enumerate(gj["features"]):
        g = f["geometry"]
        parts = g["coordinates"] if g["type"] == "MultiLineString" else [g["coordinates"]]
        for j, p in enumerate(parts):
            p = np.asarray(p, float)[:, :2]
            e, n = to_bng(p[:, 0], p[:, 1])
            res.append({**f["properties"], "fid": i, "part": j, "xy": np.column_stack([e, n])})
    return res


OVERPASS = "https://overpass-api.de/api/interpreter"


def modern_mask(shape, e_org, n_top, buf=14):
    """True where OpenStreetMap has a road, track, path, railway or waterway
    (buffered). Used to throw out ridges that are just modern features."""
    from PIL import Image, ImageDraw
    h, w = shape
    lon0, lat0 = to_ll(e_org - 50, n_top - h - 50)
    lon1, lat1 = to_ll(e_org + w + 50, n_top + 50)
    key = CACHE / f"osm_{int(e_org)}_{int(n_top)}_{w}_{h}.json"
    if key.exists():
        data = json.loads(key.read_text())
    else:
        q = f"""[out:json][timeout:60];(way[highway]({lat0},{lon0},{lat1},{lon1});
        way[railway]({lat0},{lon0},{lat1},{lon1});way[waterway]({lat0},{lon0},{lat1},{lon1});
        way[barrier~"hedge|wall|fence"]({lat0},{lon0},{lat1},{lon1}););out geom;"""
        data = None
        for attempt in range(4):
            try:
                r = requests.post(OVERPASS, data={"data": q}, timeout=90,
                                  headers={"User-Agent": "lidar-ridge-study/0.1"})
                if r.status_code == 200:
                    data = r.json()
                    break
            except requests.RequestException:
                pass
            time.sleep(10 * (attempt + 1))
        if data is None:
            print("  OSM fetch failed; no modern mask")
            return np.zeros(shape, bool)
        CACHE.mkdir(parents=True, exist_ok=True)
        key.write_text(json.dumps(data))
    im = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(im)
    for el in data.get("elements", []):
        g = el.get("geometry")
        if not g:
            continue
        e, n = to_bng(np.array([p["lon"] for p in g]), np.array([p["lat"] for p in g]))
        pts = list(zip((e - e_org).tolist(), (n_top - n).tolist()))
        if len(pts) > 1:
            d.line(pts, fill=255, width=2 * buf)
    m = np.asarray(im) > 0
    if FR:
        try:
            m = m | thin_veg(e_org, n_top, shape)
        except Exception as ex:  # keep going without the hedge mask
            print("  hedge mask failed:", ex)
    return m
