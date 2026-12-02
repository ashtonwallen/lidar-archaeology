"""Render the county's 1837 six-inch map at a private, fixed lidar shortlist."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from io import BytesIO
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
import numpy as np
from PIL import Image
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
import requests


ROOT = Path(__file__).resolve().parent
SOURCE = 'https://www.roscommoncoco.ie/maps/'
TILE_URL = 'https://www.roscommoncoco.ie/maps/data/tileLayers/1837_Six-Inch_Sheets_Z17_py_JPG/{z}/{x}/{y}.jpg'
TILE_PIXELS = 256
ZOOM = 17
HALF_WORLD_M = math.pi * 6378137.0
TILE_METRES = 2 * HALF_WORLD_M / 2 ** ZOOM
PANEL_PIXELS = 320
SITE_IDS = ('RO041-013----', 'RO041-017----', 'RO041-022----')


def crop_geometry(row):
    x, y = row['easting'], row['northing']
    half = min(99, max(75, math.ceil(row['radius_m'] + 53)))
    bounds = (x - half, y - half, x + half, y + half)
    west, south, east, north = transform_bounds('EPSG:2157', 'EPSG:3857', *bounds, densify_pts=9)
    first_column = math.floor((west + HALF_WORLD_M) / TILE_METRES)
    last_column = math.floor((east + HALF_WORLD_M) / TILE_METRES)
    first_row = math.floor((HALF_WORLD_M - north) / TILE_METRES)
    last_row = math.floor((HALF_WORLD_M - south) / TILE_METRES)
    return bounds, first_column, last_column, first_row, last_row


def tiles_for(geometry):
    _, left, right, top, bottom = geometry
    return [(x, y) for y in range(top, bottom + 1) for x in range(left, right + 1)]


def fetch_tile(key, cache):
    x, y = key
    path = cache / f'{ZOOM}-{x}-{y}.jpg'
    cached = path.is_file()
    try:
        if cached:
            payload = path.read_bytes()
        else:
            response = requests.get(TILE_URL.format(z=ZOOM, x=x, y=y), timeout=(8, 18))
            if response.status_code != 200:
                return key, (None, f'HTTP {response.status_code}')
            payload = response.content
        with Image.open(BytesIO(payload)) as image:
            if image.size != (TILE_PIXELS, TILE_PIXELS):
                return key, (None, 'unexpected tile size')
            rgb = np.array(image.convert('RGB'))
    except (requests.RequestException, OSError, ValueError) as error:
        return key, (None, type(error).__name__)
    if int(np.ptp(rgb[..., 1])) <= 2:
        return key, (None, 'uniform tile')
    if not cached:
        path.write_bytes(payload)
    return key, (rgb, 'available')


def render_crop(geometry, tiles):
    bounds, left, right, top, bottom = geometry
    tile_rows, tile_columns = bottom - top + 1, right - left + 1
    shape = (tile_rows * TILE_PIXELS, tile_columns * TILE_PIXELS)
    rgb = np.full((*shape, 3), 255, dtype='uint8')
    present = np.zeros(shape, dtype='uint8')
    report = []
    for x, y in tiles_for(geometry):
        data, status = tiles[x, y]
        report.append(dict(x=x, y=y, status=status))
        if data is None:
            continue
        start_y, start_x = (y - top) * TILE_PIXELS, (x - left) * TILE_PIXELS
        region = (slice(start_y, start_y + TILE_PIXELS), slice(start_x, start_x + TILE_PIXELS))
        rgb[region] = data
        present[region] = 1

    pixel = TILE_METRES / TILE_PIXELS
    source = from_origin(-HALF_WORLD_M + left * TILE_METRES, HALF_WORLD_M - top * TILE_METRES, pixel, pixel)
    west, south, east, north = bounds
    grid = from_origin(west, north, (east - west) / PANEL_PIXELS, (north - south) / PANEL_PIXELS)
    arguments = dict(src_transform=source, src_crs='EPSG:3857', dst_transform=grid, dst_crs='EPSG:2157')
    destination = np.empty((3, PANEL_PIXELS, PANEL_PIXELS), dtype='uint8')
    availability = np.zeros((PANEL_PIXELS, PANEL_PIXELS), dtype='uint8')
    reproject(source=present, destination=availability, **arguments, resampling=Resampling.nearest)
    reproject(source=np.moveaxis(rgb, -1, 0), destination=destination, **arguments, resampling=Resampling.bilinear)
    pixels = np.moveaxis(destination, 0, -1)
    valid = availability == 1
    pixels[~valid] = [232, 236, 239]
    coverage = float(valid.mean())
    detail = float(np.std(pixels[..., 1][valid])) if valid.any() else 0.0
    if coverage == 0:
        status = 'No map data'
    elif detail < 2.2:
        status = 'No legible map detail'
    elif coverage < 0.99:
        status = f'Partial map coverage ({coverage:.0%})'
    else:
        status = 'Available'
    return pixels, dict(status=status, map_coverage=coverage, grayscale_std=round(detail, 3), tiles=report)


def make_panels(rows, geometries, crops, output):
    columns = min(4, len(rows))
    nrows = math.ceil(len(rows) / columns)
    figure, panel = plt.subplots(nrows, columns, figsize=(2.82 * columns, 2.88 * nrows + 0.5), squeeze=False)
    for axis, row, geometry, (pixels, report) in zip(panel.flat, rows, geometries, crops):
        half = (geometry[0][2] - geometry[0][0]) / 2
        axis.imshow(pixels, extent=(-half, half, -half, half), interpolation='nearest')
        axis.add_patch(Circle((0, 0), row['radius_m'], ec='#ac2823', ls='--', lw=0.9, fill=False, alpha=0.9))
        axis.plot(0, 0, marker='+', color='#ac2823', ms=5.5, mew=1.2)
        axis.plot([-half + 8, -half + 58], [-half + 11] * 2, color='white', lw=3.8, solid_capstyle='butt')
        axis.plot([-half + 8, -half + 58], [-half + 11] * 2, color='black', lw=1.7, solid_capstyle='butt')
        axis.text(-half + 8, -half + 14, '50 m', color='black', fontsize=7,
                  bbox=dict(facecolor='white', alpha=0.76, edgecolor='none', pad=1))
        axis.annotate('N', xy=(half - 10, half - 9), xytext=(half - 10, half - 24),
                      ha='center', va='top', color='black', fontsize=7,
                      bbox=dict(facecolor='white', alpha=0.8, edgecolor='none', pad=0.8),
                      arrowprops=dict(arrowstyle='-|>', color='black', lw=0.75))
        status = report['status']
        title = row.get('label') or f"Rank {row['rank']:02d}  ·  r {row['radius_m']:.0f} m"
        if status != 'Available':
            title = f'{title}\n{status}'
        axis.set_title(title, fontsize=8.5, loc='left')
    for axis in panel.flat:
        axis.set_axis_off()
    figure.text(0.018, 0.018, '1837 Ordnance Survey six-inch map  ·  Roscommon County Council  ·  ITM grid north',
                fontsize=8, color='#3b3f43')
    figure.tight_layout(pad=1.0, rect=(0.0, 0.06, 1.0, 1.0))
    figure.savefig(output, dpi=125, facecolor='white')
    plt.close(figure)


def read_rows(ranked, validation_register):
    if validation_register:
        sites = json.loads(validation_register.read_text(encoding='utf-8-sig'))
        by_id = {site['id']: site for site in sites if site['id'] in SITE_IDS}
        return [dict(rank=index, easting=float(by_id[site_id]['easting']), northing=float(by_id[site_id]['northing']),
                     radius_m=radius, label=name) for index, (site_id, radius, name) in enumerate(
                         zip(SITE_IDS, (24, 30, 35), ('Lisnagroagh', 'Carrowkeel', 'Stonepark')), 1)]
    with ranked.open(encoding='utf-8-sig', newline='') as handle:
        original = list(csv.DictReader(handle))
    rows = [dict(rank=int(row['rank']), easting=float(row['easting']), northing=float(row['northing']),
                 radius_m=float(row['radius_m'])) for row in original]
    return sorted(rows, key=lambda row: row['rank'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ranked', type=Path, default=ROOT / 'out/discovery/unmatched.csv')
    parser.add_argument('--output', type=Path, default=ROOT / 'out/discovery/historical')
    parser.add_argument('--limit', type=int, choices=range(1, 13), default=12)
    parser.add_argument('--validation-register', type=Path, help='Use three previously published raths for a live alignment check.')
    args = parser.parse_args()
    rows = read_rows(args.ranked, args.validation_register)[:args.limit]
    args.output.mkdir(parents=True, exist_ok=True)
    report = dict(source=SOURCE, tile_url_template=TILE_URL, zoom=ZOOM, projection='EPSG:2157',
                  validation=bool(args.validation_register), panels=[])
    if rows:
        cache = args.output / 'tiles'
        cache.mkdir(exist_ok=True)
        windows = [crop_geometry(row) for row in rows]
        keys = sorted({key for window in windows for key in tiles_for(window)})
        with ThreadPoolExecutor(max_workers=4) as pool:
            tiles = dict(pool.map(lambda key: fetch_tile(key, cache), keys))
        crops = [render_crop(window, tiles) for window in windows]
        report['panels'] = [dict(rank=row['rank'], span_m=window[0][2] - window[0][0], **details)
                            for row, window, (_, details) in zip(rows, windows, crops)]
        if args.validation_register:
            for details, row in zip(report['panels'], rows):
                details['control'] = row['label']
        make_panels(rows, windows, crops, args.output / '1837.png')
    (args.output / 'historical_metadata.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    available = sum(panel['status'] == 'Available' for panel in report['panels'])
    print(f'{available} of {len(rows)} 1837 map panels fully available.')


if __name__ == '__main__':
    main()
