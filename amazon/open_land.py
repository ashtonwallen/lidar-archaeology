"""Augment frontier chips with seasonal 10 m Dynamic World open-land masks."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

import ee
import numpy as np

from composites import ROOT, SIZE, compute_grid, grid_for
from download_frontier import seasons


DYNAMIC_WORLD = 'GOOGLE/DYNAMICWORLD/V1'


def open_probability(image):
    land = image.select('grass').add(image.select('crops')).add(image.select('bare')).rename('land')
    return image.select('trees').addBands(land)


def seasonal_open(footprint, years, grid):
    collection = ee.ImageCollection(DYNAMIC_WORLD).filterBounds(footprint)
    stack = []
    for year in years:
        season = collection.filterDate(f'{year}-06-01', f'{year}-10-01').map(open_probability)
        median = season.median()
        available = season.select('land').count().gte(3)
        exposed = median.select('land').gte(0.50).And(median.select('trees').lt(0.40)).And(available)
        stack.append(exposed.unmask(0).toByte().rename(f'open_{year}'))
    return compute_grid(ee.Image.cat(stack), 10, *grid)


def write_open_chip(site, chips, output):
    grid = grid_for(site)
    epsg, west, north = grid
    year = int(site['loss_year'])
    filename = f"{site['id']}_10m.npz"
    target = output / filename
    if not target.exists():
        with np.load(chips / filename, allow_pickle=False) as source:
            data = {name: source[name] for name in source.files}
        footprint = ee.Geometry.Rectangle([west, north - SIZE, west + SIZE, north], epsg, False)
        open_seasons = seasonal_open(footprint, seasons(year)[1:], grid)
        data.update({key: value.astype(bool) for key, value in open_seasons.items()})
        temp = target.with_suffix('.tmp.npz')
        np.savez_compressed(temp, **data)
        temp.replace(target)
    with np.load(target, allow_pickle=False) as arrays:
        mask = arrays[f'mask_{year}']
        return {name: int(np.count_nonzero(mask & arrays[name])) for name in arrays.files if name.startswith('open_')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = ROOT / 'out/frontier'
    parser.add_argument('--inventory', type=Path, default=base / 'inventory.json')
    parser.add_argument('--chips', type=Path, default=base / 'chips')
    parser.add_argument('--output', type=Path, default=base / 'open_chips')
    parser.add_argument('--project', required=True)
    parser.add_argument('--workers', type=int, default=8)
    args = parser.parse_args()
    sites = json.loads(args.inventory.read_text(encoding='utf-8-sig'))
    args.output.mkdir(parents=True, exist_ok=True)
    ee.Initialize(project=args.project)
    counts = {}
    failures = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(write_open_chip, site, args.chips, args.output): site['id'] for site in sites}
        for job in as_completed(jobs):
            key = jobs[job]
            try:
                counts[key] = job.result()
            except (ee.EEException, OSError, KeyError, ValueError) as error:
                failures[key] = type(error).__name__
            done = len(counts) + len(failures)
            if done % 12 == 0 or done == len(sites):
                print(f'{done}/{len(sites)} open-land masks processed, {len(failures)} failed.', flush=True)
    (args.output / 'coverage.json').write_text(json.dumps({
        'open_loss_pixels': counts, 'failures': failures}, indent=2) + '\n', encoding='utf-8')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
