"""Assemble the one independently selected Roscommon discovery terrain block."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

from fetch_holdout_terrain import HOLDOUT_COVERAGE, HOLDOUT_QUERY, fetch_archive, fetch_tile_index, read_elevation
from fetch_terrain import ATTRIBUTION, NODATA, ROOT, TILE_SIZE, mosaic, write_json, write_raster, write_validity


def rectangle_distance(first, second):
    dx = max(second[0] - first[2], first[0] - second[2], 0)
    dy = max(second[1] - first[3], first[1] - second[3], 0)
    return math.hypot(dx, dy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'inputs' / 'discovery')
    parser.add_argument('--plan', type=Path, help='Frozen block in Irish Transverse Mercator.')
    args = parser.parse_args()
    plan_path = args.plan or args.output / 'terrain_plan.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8-sig'))
    bounds = plan['bounds_itm']
    west, south, east, north = bounds
    prior = {name: json.loads(path.read_text(encoding='utf-8'))['bounds_itm'] for name, path in {
        'development': ROOT / 'inputs' / 'terrain_manifest.json',
        'holdout': ROOT / 'inputs' / 'holdout' / 'terrain_manifest.json',
    }.items()}
    distance = {name: rectangle_distance(bounds, old) for name, old in prior.items()}
    if min(distance.values()) < 100:
        raise ValueError('The frozen discovery block overlaps a prior block or its 100 m buffer.')
    dimensions = tuple((end - start) // TILE_SIZE for start, end in ((west, east), (south, north)))
    if (dimensions not in {(2, 2), (2, 3), (3, 2)}
            or any(coordinate % TILE_SIZE for coordinate in bounds)):
        raise ValueError('Discovery requires one aligned 2×2, 2×3 or 3×2 block.')

    raw = args.output / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    index = ROOT / 'inputs' / 'holdout' / 'gsi_2016_roscommon_tiles.json'
    tiles = fetch_tile_index(index)
    chosen = [tiles[x, y] for x in range(west, east, TILE_SIZE) for y in range(south, north, TILE_SIZE)]
    if sorted(tile['name'] for tile in chosen) != sorted(plan['tiles']):
        raise ValueError('The frozen tile list does not match the chosen bounds.')
    with ThreadPoolExecutor(max_workers=4) as pool:
        archives = list(pool.map(lambda tile: fetch_archive(tile, raw), chosen))
    with TemporaryDirectory(prefix='gsi-discovery-') as scratch:
        arrays, sources = zip(*(read_elevation(tile, archive, Path(scratch))
                                for tile, archive in zip(chosen, archives, strict=True)))
    dtm = mosaic({'bounds_itm': bounds, 'tiles': chosen}, arrays, 'dtm')
    valid = dtm != NODATA
    count = int(valid.sum())
    area = count / 1e6
    write_raster(args.output / 'dtm.tif', dtm, bounds)
    write_validity(args.output / 'dtm_valid.tif', valid, bounds)
    manifest = {
        'survey': 'Geological Survey Ireland / Discovery Programme / DCHG Roscommon, 2016',
        'coverage_service': HOLDOUT_COVERAGE, 'coverage_query': HOLDOUT_QUERY,
        'coverage_sha256': sha256(index.read_bytes()).hexdigest(),
        'bounds_itm': bounds, 'crs_epsg': 2157, 'vertical_datum': 'Malin Head',
        'resolutions_m': {'native': 1, 'mosaic': 1}, 'shape_rows_cols': list(dtm.shape),
        'nominal_area_km2': dtm.size / 1e6, 'valid_terrain_km2': area, 'valid_terrain_pixels': count,
        'nodata': NODATA, 'dtm': 'dtm.tif', 'validity_mask': 'dtm_valid.tif',
        'dtm_sha256': sha256((args.output / 'dtm.tif').read_bytes()).hexdigest(),
        'source_tiles': list(sources), 'selection': plan,
        'previous_blocks_itm': prior, 'distance_from_previous_blocks_m': distance,
        'attribution': ATTRIBUTION,
    }
    write_json(args.output / 'terrain_manifest.json', manifest)
    print(f'Prepared one {dtm.shape[1]}×{dtm.shape[0]} native 1 m DTM with {area:.3f} km² valid.', flush=True)


if __name__ == '__main__':
    main()
