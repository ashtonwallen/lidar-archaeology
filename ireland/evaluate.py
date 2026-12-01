"""Cross-match blind terrain ranks and render a small private review sheet."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from io import BytesIO
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse
import numpy as np
from PIL import Image
import rasterio
from rasterio.windows import Window, bounds as window_bounds
import requests
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree


ROOT = Path(__file__).resolve().parent
ESRI = 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export'
CONTROL_MARGIN_M = 60
MAX_MATCH_M = 20
MIN_CONTROL_COVER = 0.95


def is_rath(site):
    return site['class'].strip().casefold() == 'ringfort - rath'


def near_records(ranked, sites):
    coords = np.array([[item['easting'], item['northing']] for item in sites], dtype=float)
    tree = cKDTree(coords.reshape(-1, 2))
    claimed = set()
    matched = []
    for candidate in ranked:
        point = np.array([candidate['easting'], candidate['northing']], dtype=float)
        radius = float(candidate['radius_m'])
        tolerance = min(MAX_MATCH_M, 0.70 * radius + 3)
        nearby = [(float(np.linalg.norm(coords[i] - point)), sites[i])
                  for i in tree.query_ball_point(point, tolerance)]
        nearby.sort(key=lambda item: (item[0], item[1]['id']))
        raths = [(distance, site) for distance, site in nearby if is_rath(site)]
        first = next((pair for pair in raths if pair[1]['id'] not in claimed), None)
        row = dict(candidate, register_id='', register_class='', register_townland='',
                   register_distance_m='', register_association='none', register_control_role='')
        if first:
            distance, site = first
            claimed.add(site['id'])
            row['register_association'] = 'rath proximity'
        elif raths:
            distance, site = raths[0]
            row['register_association'] = 'duplicate rath proximity'
        elif nearby:
            distance, site = nearby[0]
            row['register_association'] = 'other register record'
        else:
            matched.append(row)
            continue
        row.update(register_id=site['id'], register_class=site['class'], register_townland=site['townland'],
                   register_distance_m=round(distance, 2),
                   register_control_role=(site.get('control') or {}).get('role', ''))
        matched.append(row)
    return matched


def interior_raths(dataset, sites):
    west, south, east, north = dataset.bounds
    inner = [site for site in sites if is_rath(site)
             and west + CONTROL_MARGIN_M <= float(site['easting']) <= east - CONTROL_MARGIN_M
             and south + CONTROL_MARGIN_M <= float(site['northing']) <= north - CONTROL_MARGIN_M]
    result = []
    for site in inner:
        row, col = dataset.index(float(site['easting']), float(site['northing']))
        side = CONTROL_MARGIN_M * 2
        window = Window(col - CONTROL_MARGIN_M, row - CONTROL_MARGIN_M, side, side)
        values = dataset.read(1, window=window, masked=True, out_dtype='float32').filled(np.nan)
        cover = float(np.count_nonzero(np.isfinite(values)) / side**2)
        if not np.isfinite(values[CONTROL_MARGIN_M, CONTROL_MARGIN_M]):
            cover = 0.0
        result.append((site, cover))
    return result


def crop(dataset, candidate):
    x, y = float(candidate['easting']), float(candidate['northing'])
    outer_radius = float(candidate.get('semi_major_m') or candidate['radius_m'])
    size = math.ceil(max(outer_radius + 28, 57))
    row, col = dataset.index(x, y)
    window = Window(col - size, row - size, 2 * size + 1, 2 * size + 1)
    z = dataset.read(1, window=window, boundless=True, masked=True, out_dtype='float32').filled(np.nan)
    bounds = window_bounds(window, dataset.transform)
    return z, bounds, x, y


def aerial(bounds, rank, cache):
    bbox = ','.join(f'{value:.3f}' for value in bounds)
    fingerprint = sha256(bbox.encode()).hexdigest()[:10]
    path = cache / f'{rank:03d}_{fingerprint}.jpg'
    if path.exists():
        with Image.open(path) as saved:
            return np.asarray(saved.convert('RGB')).copy()
    try:
        response = requests.get(ESRI, params={
            'bbox': bbox, 'bboxSR': 2157, 'imageSR': 2157,
            'size': '256,256', 'format': 'jpg', 'f': 'image',
        }, timeout=(8, 18))
        response.raise_for_status()
        with Image.open(BytesIO(response.content)) as received:
            result = np.asarray(received.convert('RGB')).copy()
    except (requests.RequestException, OSError):
        return None
    path.write_bytes(response.content)
    return result


def terrain_views(z):
    valid = np.isfinite(z)
    fill = np.where(valid, z, np.nanmedian(z))
    weights = gaussian_filter(valid.astype('float32'), 10)
    total = gaussian_filter(np.where(valid, z, 0), 10)
    smooth = np.divide(total, weights, out=np.full_like(total, np.nan), where=weights > 0)
    relief = np.where(valid, z - smooth, np.nan)
    south_slope, east_slope = np.gradient(gaussian_filter(fill, 0.55))
    sun = np.deg2rad(315)
    horizontal = np.cos(np.deg2rad(35))
    lit = (np.sin(np.deg2rad(35)) - horizontal * np.sin(sun) * east_slope
           + horizontal * np.cos(sun) * south_slope)
    lit /= np.sqrt(1 + south_slope**2 + east_slope**2)
    return np.where(valid, lit, np.nan), relief


def draw_review(path, ranked, chips, photos, fit=True):
    fig, grid = plt.subplots(len(ranked), 3, squeeze=False, figsize=(6.8, 1.76 * len(ranked) + 0.35),
                             layout='constrained')
    middle = 'Local relief and ring fit' if fit else 'Local relief'
    for ax, label in zip(grid[0], ('Terrain hillshade', middle, 'Esri World Imagery')):
        ax.set_title(label, fontsize=9)
    for cells, candidate, (z, bounds, x, y), photo in zip(grid, ranked, chips, photos):
        west, south, east, north = bounds
        extent = (west - x, east - x, south - y, north - y)
        light, relief = terrain_views(z)
        amplitude = float(np.clip(np.nanpercentile(np.abs(relief), 96), 0.28, 1.4))
        cells[0].imshow(light, cmap='gray', extent=extent, vmin=0.18, vmax=0.89)
        cells[1].imshow(relief, cmap='RdBu_r', extent=extent, vmin=-amplitude, vmax=amplitude)
        if fit:
            style = {'fill': False, 'ec': '#f7dc3e', 'linewidth': 0.85, 'linestyle': '--'}
            if candidate.get('shape') == 'ellipse':
                outline = Ellipse((0, 0), 2 * float(candidate['semi_major_m']), 2 * float(candidate['semi_minor_m']),
                                  angle=90 - float(candidate['axis_bearing_deg']), **style)
            else:
                outline = Circle((0, 0), float(candidate['radius_m']), **style)
            cells[1].add_patch(outline)
        if photo is None:
            cells[2].text(0.5, 0.5, 'Image unavailable', ha='center', va='center', transform=cells[2].transAxes)
        else:
            cells[2].imshow(photo, extent=extent)
            cells[2].plot(0, 0, '+', color='#ffe474', markersize=5)
        for ax in cells:
            ax.set_xlim(extent[:2])
            ax.set_ylim(extent[2:])
            ax.set_aspect('equal')
            ax.set_axis_off()
        color = {'facecolor': 'black', 'pad': 2, 'alpha': 0.70}
        caption = candidate.get('label') or f"{int(candidate['rank']):02d}   r {float(candidate['radius_m']):.0f} m"
        cells[0].text(0.04, 0.96, caption,
                      ha='left', va='top', color='white', fontsize=7, bbox=color, transform=cells[0].transAxes)
        start, height = extent[0] + 6, extent[2] + 8
        cells[0].plot([start, start + 20], [height, height], color='white', lw=1.25)
        cells[0].text(start, height + 3, '20 m', color='white', fontsize=6)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fetch_aerial_views(rows, chips, cache, skip):
    if skip or not rows:
        return [None] * len(rows)
    cache.mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(aerial, chip[1], int(row['rank']), cache) for row, chip in zip(rows, chips)]
        return [job.result() for job in jobs]


def missed_controls(positives, associated):
    cases = []
    for site, cover in positives:
        if not site.get('pilot_positive') or cover < MIN_CONTROL_COVER or site['id'] in associated:
            continue
        control = site.get('control') or {}
        dimensions = control.get('reported_max_external_diameter_m') or control.get('interior_diameter_m') or [70]
        cases.append(dict(site, radius_m=max(dimensions) / 2, rank=len(cases) + 1, label=site['id'].rstrip('-')))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ranked', type=Path, default=ROOT / 'out/ranked.csv')
    parser.add_argument('--register', type=Path, default=ROOT / 'inputs/register.json')
    parser.add_argument('--dtm', type=Path, default=ROOT / 'inputs/dtm.tif')
    parser.add_argument('--output', type=Path, default=ROOT / 'out/review')
    parser.add_argument('--limit', type=int, choices=range(1, 13), default=12)
    parser.add_argument('--skip-aerial', action='store_true')
    parser.add_argument('--missed-controls', action='store_true', help='Render the covered physical controls absent from the ranks.')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cache = args.output / 'aerial'
    with args.ranked.open(encoding='utf-8-sig', newline='') as handle:
        ranked = sorted(csv.DictReader(handle), key=lambda row: int(row['rank']))
    sites = json.loads(args.register.read_text(encoding='utf-8-sig'))
    matches = near_records(ranked, sites)
    top = matches[:args.limit]
    associated = {row['register_id']: int(row['rank']) for row in matches
                  if row['register_association'] == 'rath proximity'}
    with rasterio.open(args.dtm) as terrain:
        if terrain.crs.to_epsg() != 2157 or terrain.res != (1, 1):
            raise ValueError('Expected a 1 m Irish Transverse Mercator terrain raster.')
        positives = interior_raths(terrain, sites)
        chips = [crop(terrain, candidate) for candidate in top]
        if args.missed_controls:
            missed = missed_controls(positives, associated)
            controls = [crop(terrain, site) for site in missed]
    photos = fetch_aerial_views(top, chips, cache, args.skip_aerial)
    if args.missed_controls and missed:
        control_photos = fetch_aerial_views(missed, controls, args.output / 'control_aerial', args.skip_aerial)
        draw_review(args.output / 'missed_controls.png', missed, controls, control_photos, fit=False)
    if top:
        draw_review(args.output / 'shortlist.png', top, chips, photos)
        with (args.output / 'register_matches.csv').open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(matches[0]))
            writer.writeheader()
            writer.writerows(matches)
    summary = {
        'ranked': len(matches), 'shortlist': len(top), 'aerials': sum(photo is not None for photo in photos),
        'top_rath_proximities': [int(row['rank']) for row in top if row['register_association'] == 'rath proximity'],
        'interior_raths': [{'id': site['id'], 'valid_fraction': cover, 'matched_rank': associated.get(site['id']),
                            'control_role': (site.get('control') or {}).get('role', ''),
                            'pilot_positive': bool(site.get('pilot_positive'))}
                           for site, cover in positives],
    }
    (args.output / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f"{len(top)} of {len(matches)} ranks rendered. {len(summary['top_rath_proximities'])} "
          f"rath proximities in shortlist, {summary['aerials']} aerial images, "
          f"{sum(cover >= MIN_CONTROL_COVER for _, cover in positives)} adequately covered interior raths.")


if __name__ == '__main__':
    main()
