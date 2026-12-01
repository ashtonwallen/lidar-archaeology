"""Download before/after Sentinel-2 chips for the recent-loss pilot inventory."""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path

import ee
import numpy as np

from composites import ROOT, SIZE, grid_for, request_stack


def seasons(loss_year):
    return sorted({loss_year - 1, min(loss_year + 1, 2026), 2026})


def download(site, inventory, output):
    loss_year = int(site['loss_year'])
    years = seasons(loss_year)
    target = output / f"{site['id']}_10m.npz"
    epsg, west, north = grid_for(site)
    grid = [int(epsg.split(':')[1]), west, north]
    if target.exists():
        with np.load(target, allow_pickle=False) as stored:
            if ('grid' in stored and stored['grid'].tolist() == grid
                    and f'mask_{loss_year}' in stored and all(f'N_{year}' in stored for year in years)):
                return False

    with np.load(inventory.parent / site['mask_path'], allow_pickle=False) as stored:
        mask = stored['clearing'].astype(bool)
    if mask.shape != (SIZE // 10, SIZE // 10) or not mask.any():
        raise ValueError('The clearing mask must be nonempty and match the Sentinel-2 pixel grid.')

    data = request_stack(site, 10, years)
    temporary = target.with_suffix('.tmp.npz')
    np.savez_compressed(temporary, **data, **{f'mask_{loss_year}': mask}, grid=grid)
    temporary.replace(target)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, default=ROOT / 'out/frontier/inventory.json')
    parser.add_argument('--output', type=Path, default=ROOT / 'out/frontier/chips')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--project', required=True, help='Earth Engine enabled Google Cloud project.')
    args = parser.parse_args()
    sites = json.loads(args.inventory.read_text(encoding='utf-8-sig'))
    args.output.mkdir(parents=True, exist_ok=True)
    ee.Initialize(project=args.project)
    downloaded = cached = 0
    failures = {}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(download, site, args.inventory, args.output): site['id'] for site in sites}
        for future in as_completed(jobs):
            try:
                if future.result():
                    downloaded += 1
                else:
                    cached += 1
            except (ee.EEException, OSError, KeyError, ValueError) as error:
                failures[jobs[future]] = type(error).__name__
            completed = downloaded + cached + len(failures)
            if completed % 12 == 0 or completed == len(sites):
                print(f'{completed}/{len(sites)} chips ({downloaded} downloaded, {cached} cached, '
                      f'{len(failures)} failed)', flush=True)
    (args.output / 'download_failures.json').write_text(json.dumps(failures, indent=2) + '\n', encoding='utf-8')
    if failures:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
