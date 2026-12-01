"""Render a private sheet of up to twelve ranked frontier candidates."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from io import BytesIO
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from pyproj import Geod, Transformer
import requests

from composites import ROOT, SIZE, grid_for
from detector import season_fields, template_for
from download_frontier import seasons


ESRI = 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/export'
REVIEW_SIZE = 300


def esri_image(bounds, epsg, target):
    if target.exists():
        with Image.open(target) as image:
            return image.convert('RGB')
    try:
        response = requests.get(ESRI, params={
            'bbox': ','.join(f'{value:.2f}' for value in bounds),
            'bboxSR': epsg, 'imageSR': epsg, 'size': f'{REVIEW_SIZE},{REVIEW_SIZE}',
            'format': 'jpg', 'f': 'image',
        }, timeout=(10, 20))
        response.raise_for_status()
        with Image.open(BytesIO(response.content)) as image:
            result = image.convert('RGB')
    except (requests.RequestException, OSError):
        return None
    target.write_bytes(response.content)
    return result


def rgb(arrays, year):
    data = np.stack([arrays[f'B{band}_{year}'] for band in (4, 3, 2)], axis=-1)
    return np.sqrt(np.clip((data - 0.025) / 0.24, 0, 1))


def build_panels(candidate, site, chips, cache):
    epsg, west, north = grid_for(site)
    to_grid = Transformer.from_crs('EPSG:4326', epsg, always_xy=True)
    x, y = to_grid.transform(float(candidate['longitude']), float(candidate['latitude']))
    half_size = max(220, float(candidate['radius_m']) * 1.5 + 65)
    bounds = [x - half_size, y - half_size, x + half_size, y + half_size]
    before, *_, recent = seasons(int(site['loss_year']))
    year = int(candidate.get('year') or recent)

    with np.load(chips / f"{site['id']}_10m.npz", allow_pickle=False) as arrays:
        band = candidate['band']
        fields, _ = season_fields(arrays, year)
        signal = fields[band]
        mask = arrays[f"mask_{site['loss_year']}"]
        data = {'before': rgb(arrays, before), 'after': rgb(arrays, recent), 'signal': signal, 'mask': mask}
    cache_file = cache / f"{site['id']}_{x:.0f}_{y:.0f}_{half_size:.0f}.jpg"
    data['esri'] = esri_image(bounds, epsg.split(':')[1], cache_file)
    template = template_for(candidate['shape'], candidate['variant'],
                            float(candidate['radius_m']), float(candidate['angle_deg']))
    data['trace'] = np.column_stack((x + 10 * template.trace[:, 1], y - 10 * template.trace[:, 0]))
    return data, bounds, [west, west + SIZE, north - SIZE, north], [before, recent, year], band


def draw_row(axes, rank, candidate, panels):
    data, bounds, extent, years, band = panels
    west, south, east, north = bounds
    for ax, key in zip(axes, ('signal', 'before', 'after', 'esri')):
        ax.set_axis_off()
        ax.set_facecolor('#e5e5e5')
        if key == 'signal':
            x0 = max(0, int((west - extent[0]) / 10))
            x1 = min(SIZE // 10, int((east - extent[0]) / 10))
            y0 = max(0, int((extent[3] - north) / 10))
            y1 = min(SIZE // 10, int((extent[3] - south) / 10))
            vmin, vmax = np.nanpercentile(data[key][y0:y1, x0:x1], [4, 96])
            ax.imshow(data[key], cmap='gray', vmin=vmin, vmax=vmax, extent=extent, interpolation='nearest')
            ax.contour(data['mask'], levels=[0.5], colors=['#f68d45'], alpha=0.75, linewidths=0.5,
                       extent=(extent[0] + 5, extent[1] - 5, extent[2] + 5, extent[3] - 5), origin='upper')
            ax.plot(*data['trace'].T, color='#64e6fb', alpha=0.75, linewidth=0.7, linestyle=':')
            ax.text(0.02, 0.97, f"{rank:02}  {candidate['shape']} · {band} {years[2]}", transform=ax.transAxes,
                    color='white', va='top', fontsize=7, bbox={'facecolor': 'black', 'alpha': 0.7, 'pad': 2})
        elif key == 'esri':
            if data[key] is not None:
                ax.imshow(data[key], extent=(west, east, south, north))
            else:
                ax.text(0.5, 0.5, 'Esri image unavailable', transform=ax.transAxes, ha='center', fontsize=8)
        else:
            ax.imshow(data[key], extent=extent, interpolation='nearest')
            year = years[0 if key == 'before' else 1]
            ax.text(0.03, 0.96, str(year), transform=ax.transAxes, va='top', color='white', fontsize=7,
                    bbox={'facecolor': 'black', 'alpha': 0.7, 'pad': 2})
        ax.set_xlim(west, east)
        ax.set_ylim(south, north)
        ax.plot((west + east) / 2, (south + north) / 2, marker='+', color='#fca267', markersize=4, alpha=0.75)

    axes[0].plot([west + 20, west + 120], [south + 24] * 2, lw=1.2, color='white')
    axes[0].text(west + 20, south + 35, '100 m', fontsize=6, color='white')


def shortlist(ranked, limit):
    shapes = ('circle', 'square', 'u')
    by_rank = {}
    for shape in shapes:
        matching = [row for row in ranked if row['shape'] == shape]
        by_rank.update({int(row['rank']): row for row in matching[:limit // len(shapes)]})
    for row in ranked:
        if len(by_rank) >= limit:
            break
        by_rank.setdefault(int(row['rank']), row)
    return [by_rank[rank] for rank in sorted(by_rank)]


def omit_reviewed(ranked, previous):
    geodesic = Geod(ellps='WGS84')
    points = [(float(row['longitude']), float(row['latitude'])) for row in previous]
    remaining = []
    for row in ranked:
        x, y = float(row['longitude']), float(row['latitude'])
        if all(geodesic.inv(x, y, px, py)[2] >= 100 for px, py in points):
            remaining.append(row)
    return remaining


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = ROOT / 'out/frontier'
    parser.add_argument('--inventory', type=Path, default=base / 'inventory.json')
    parser.add_argument('--chips', type=Path, default=base / 'chips')
    parser.add_argument('--ranked', type=Path, default=base / 'ranked.csv')
    parser.add_argument('--output', type=Path, default=base / 'review')
    parser.add_argument('--start', type=int, default=1, help='First rank in this batch.')
    parser.add_argument('--limit', type=int, choices=range(1, 13), default=12)
    parser.add_argument('--balance-shapes', action='store_true', help='Spread the first batch across shape families.')
    parser.add_argument('--exclude-reviewed', type=Path, help='Skip spots within 100 m of an earlier review CSV.')
    args = parser.parse_args()
    if args.start < 1:
        parser.error('--start must be positive')
    if args.balance_shapes and args.start != 1:
        parser.error('Shape balancing is only available for the first batch.')
    cache = args.output / 'esri'
    cache.mkdir(parents=True, exist_ok=True)
    inventory = {row['id']: row for row in json.loads(args.inventory.read_text(encoding='utf-8-sig'))}
    with args.ranked.open(encoding='utf-8-sig', newline='') as handle:
        ranked = list(csv.DictReader(handle))
    if args.exclude_reviewed:
        with args.exclude_reviewed.open(encoding='utf-8-sig', newline='') as handle:
            ranked = omit_reviewed(ranked, list(csv.DictReader(handle)))
    candidates = (shortlist(ranked, args.limit) if args.balance_shapes
                  else ranked[args.start - 1:args.start - 1 + args.limit])
    if not candidates:
        print('No candidates in this batch.')
        return

    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(build_panels, row, inventory[row['id']], args.chips, cache) for row in candidates]
        panels = [future.result() for future in futures]

    count = len(candidates)
    fig, axes = plt.subplots(count, 4, squeeze=False, figsize=(8.2, count * 1.9 + 0.30), layout='constrained')
    for ax, title in zip(axes[0], ('Detector fit and clearing edge', 'Sentinel-2 before',
                                  'Sentinel-2 after', 'Esri World Imagery · date varies')):
        ax.set_title(title, fontsize=8)
    for row, candidate, data in zip(axes, candidates, panels):
        draw_row(row, int(candidate['rank']), candidate, data)
    stem = 'review_balanced' if args.balance_shapes else f'review_{args.start:03}-{args.start + count - 1:03}'
    output = args.output / f'{stem}.png'
    fig.savefig(output, dpi=112)
    plt.close(fig)
    with (args.output / f'{stem}.csv').open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=[*candidates[0], 'esri_retrieved'])
        writer.writeheader()
        writer.writerows({**row, 'esri_retrieved': data[0]['esri'] is not None}
                         for row, data in zip(candidates, panels))
    print(f'{count} shortlisted candidates rendered; {sum(row[0]["esri"] is not None for row in panels)} Esri images.')


if __name__ == '__main__':
    main()
