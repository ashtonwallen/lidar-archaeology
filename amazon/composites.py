"""Download dry-season Sentinel-2 pixel chips at published control sites."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
import json
import math
from pathlib import Path

import ee
import numpy as np
from pyproj import Transformer


ROOT = Path(__file__).resolve().parent
YEARS = (2021, 2023, 2024, 2025, 2026)
BANDS = {10: ['B2', 'B3', 'B4', 'B8', 'NDVI'], 20: ['B8A', 'B11', 'B12', 'NDMI']}
SR = 'COPERNICUS/S2_SR_HARMONIZED'
CLOUD = 'GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED'
SIZE = 1440


def grid_for(site):
    longitude = site['longitude']
    latitude = site['latitude']
    zone = math.floor((longitude + 180) / 6) + 1
    epsg = f'EPSG:{(32700 if latitude < 0 else 32600) + zone}'
    transform = Transformer.from_crs('EPSG:4326', epsg, always_xy=True)
    x, y = transform.transform(longitude, latitude)
    west = math.floor((x - SIZE / 2) / 60) * 60
    north = math.ceil((y + SIZE / 2) / 60) * 60
    return epsg, west, north


def mask_and_index(image):
    scl = image.select('SCL')
    valid_scl = scl.remap([2, 4, 5, 6, 7], [1, 1, 1, 1, 1], 0)
    clear = image.select('cs_cdf').gte(0.60).And(valid_scl)
    reflectance = image.select(['B2', 'B3', 'B4', 'B8', 'B8A', 'B11', 'B12'])
    reflectance = reflectance.multiply(0.0001).toFloat().updateMask(clear)
    return reflectance.addBands([
        reflectance.normalizedDifference(['B8', 'B4']).rename('NDVI'),
        reflectance.normalizedDifference(['B8A', 'B11']).rename('NDMI'),
    ])


def request_stack(site, resolution, years):
    epsg, west, north = grid_for(site)
    rectangle = ee.Geometry.Rectangle([west, north - SIZE, west + SIZE, north], epsg, False)
    s2 = ee.ImageCollection(SR).filterBounds(rectangle)
    score = ee.ImageCollection(CLOUD)
    bands = BANDS[resolution]
    stack = []
    for year in years:
        dates = s2.filterDate(f'{year}-06-01', f'{year}-10-01')
        clear = dates.linkCollection(score, ['cs_cdf']).map(mask_and_index)
        season = clear.select(bands).median()
        counts = clear.select(bands[0]).count().rename('N')
        stack.append(season.addBands(counts).unmask(-9999).toFloat().rename(
            [f'{band}_{year}' for band in [*bands, 'N']]
        ))

    return compute_grid(ee.Image.cat(stack), resolution, epsg, west, north)


def compute_grid(image, resolution, epsg, west, north):
    pixels = ee.data.computePixels({
        'expression': image,
        'fileFormat': 'NUMPY_NDARRAY',
        'grid': {
            'dimensions': {'width': SIZE // resolution, 'height': SIZE // resolution},
            'crsCode': epsg,
            'affineTransform': {
                'scaleX': resolution, 'scaleY': -resolution, 'shearX': 0, 'shearY': 0,
                'translateX': west, 'translateY': north,
            },
        },
    })
    array = pixels if isinstance(pixels, np.ndarray) else np.load(BytesIO(pixels), allow_pickle=False)
    return {key: np.where(array[key] == -9999, np.nan, array[key]) for key in array.dtype.names}


def download_site(site, years, output):
    for resolution in BANDS:
        target = output / f"{site['id']}_{resolution}m.npz"
        keys = [f'NDVI_{year}' for year in years]
        if resolution == 20:
            keys = [f'NDMI_{year}' for year in years]
        if target.exists():
            with np.load(target, allow_pickle=False) as existing:
                if all(key in existing.files for key in keys):
                    print(f"{site['id']} {resolution} m cached", flush=True)
                    continue
        data = request_stack(site, resolution, years)
        temporary = target.with_suffix('.tmp.npz')
        np.savez_compressed(temporary, **data)
        temporary.replace(target)
        print(f"{site['id']} {resolution} m downloaded", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controls', type=Path, default=ROOT / 'inputs' / 'controls.json')
    parser.add_argument('--site', action='append', help='Limit to a control id; repeat as needed.')
    parser.add_argument('--year', action='append', type=int, help='Limit to a dry season; repeat as needed.')
    parser.add_argument('--output', type=Path, default=ROOT / 'out' / 'chips')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--project', required=True, help='Earth Engine enabled Google Cloud project.')
    args = parser.parse_args()
    sites = json.loads(args.controls.read_text(encoding='utf-8-sig'))
    if args.site:
        sites = [site for site in sites if site['id'] in args.site]
        if {site['id'] for site in sites} != set(args.site):
            parser.error('Unknown control id.')
    args.output.mkdir(parents=True, exist_ok=True)
    ee.Initialize(project=args.project)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download_site, site, args.year or YEARS, args.output) for site in sites]
        for future in futures:
            future.result()


if __name__ == '__main__':
    main()
