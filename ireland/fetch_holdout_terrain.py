"""Assemble one independent DTM holdout from GSI's 2016 Roscommon survey."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from urllib.parse import urlparse
from xml.etree import ElementTree
from zipfile import ZipFile, is_zipfile

import numpy as np
import rasterio
from rasterio.transform import from_origin
import requests

from fetch_terrain import (
    ATTRIBUTION, CRS_ITM, EDGE_MARGIN, NODATA, ROOT, TILE_SIZE, coverage_tiles,
    mosaic, write_json, write_raster, write_validity,
)


HOLDOUT_COVERAGE = ('https://gsi.geodata.gov.ie/server/rest/services/Lidar/'
                    'IE_GSI_LiDAR_Coverage_GSI_DCHG_DP_IE26_ITM/FeatureServer/0')
HOLDOUT_QUERY = {'f': 'json', 'where': "upper(COUNTY) LIKE '%ROSCOMMON%' AND RESOLUTION = 1",
                 'outFields': '*', 'outSR': 2157}
SEPARATION_MARGIN_M = 100
CONTROL_HALF_WINDOW_M = 60
MIN_VALID_FRACTION = 0.95
MIN_EXTANT = 6
MIN_VALID_KM2 = 8
MAX_VALID_KM2 = 20


def fetch_tile_index(index):
    if not index.exists():
        response = requests.get(f'{HOLDOUT_COVERAGE}/query', params=HOLDOUT_QUERY, timeout=40)
        response.raise_for_status()
        result = response.json()
        if 'error' in result or result.get('exceededTransferLimit'):
            raise RuntimeError('Incomplete official GSI holdout tile index.')
        write_json(index, result)
    return coverage_tiles(index)


def candidate_blocks(tiles, references, excluded):
    candidates = []
    prior_west, prior_south, prior_east, prior_north = excluded
    for west, south in sorted(tiles):
        east, north = west + 2 * TILE_SIZE, south + 2 * TILE_SIZE
        outside = (east <= prior_west - SEPARATION_MARGIN_M
                   or west >= prior_east + SEPARATION_MARGIN_M
                   or north <= prior_south - SEPARATION_MARGIN_M
                   or south >= prior_north + SEPARATION_MARGIN_M)
        if not outside:
            continue
        keys = [(west + i * TILE_SIZE, south + j * TILE_SIZE) for i in range(2) for j in range(2)]
        if not all(key in tiles for key in keys):
            continue
        interior = [site for site in references
                    if west + EDGE_MARGIN <= site['easting'] < east - EDGE_MARGIN
                    and south + EDGE_MARGIN <= site['northing'] < north - EDGE_MARGIN]
        extant = [site for site in interior if site['extant_description']]
        candidates.append({'bounds_itm': [west, south, east, north], 'tiles': [tiles[key] for key in keys],
                           'interior': interior, 'nominal_extant': len(extant),
                           'nominal_extant_rmp': sum(site.get('rmp_page') is not None for site in extant)})
    return sorted(candidates, key=lambda block: (-block['nominal_extant'], -block['nominal_extant_rmp'],
                                                 block['bounds_itm']))


def fetch_archive(tile, raw):
    url = urlparse(tile['url'])
    if url.scheme != 'https' or url.hostname != 'gsi.geodata.gov.ie' or Path(url.path).suffix != '.zip':
        raise ValueError('Unexpected GSI holdout archive URL.')
    target = raw / f"{tile['name']}.zip"
    if not target.exists():
        temporary = target.with_suffix('.download')
        with requests.get(tile['url'], stream=True, timeout=(15, 90)) as response:
            response.raise_for_status()
            with temporary.open('wb') as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    output.write(chunk)
        if not is_zipfile(temporary):
            raise ValueError(f"Invalid official GSI ZIP for {tile['name']}.")
        temporary.replace(target)
    return target


def read_elevation(tile, archive, scratch):
    west, south, east, north = tile['bounds_itm']
    with ZipFile(archive) as source:
        dtm_files = [name for name in source.namelist() if name.casefold().endswith('_dtm.asc')]
        if len(dtm_files) != 1:
            raise ValueError(f'Expected one named bare-earth ASCII grid in {archive.name}.')
        member = dtm_files[0]
        metadata = ElementTree.fromstring(source.read(member.removesuffix('.asc') + '.xml'))
        rectangle = metadata.find('./kmRectangle/Rectangle')
        if rectangle is None or rectangle.attrib.get('srsName') != '2157':
            raise ValueError(f'{archive.name} has no embedded confirmation of the ITM CRS.')
        coordinates = rectangle.find('{http://www.opengis.net/gml}coordinates').text
        recorded_bounds = [float(value) for value in coordinates.replace(',', ' ').split()]
        if recorded_bounds != [west, south, east, north] or float(metadata.findtext('resolution')) != 1:
            raise ValueError(f'{archive.name} metadata disagree with its 1 m tile index.')
        raster = scratch / PurePosixPath(member).name
        with source.open(member) as compressed, raster.open('wb') as uncompressed:
            copyfileobj(compressed, uncompressed, length=1024 * 1024)
        has_dsm = any(name.casefold().endswith('_dsm.asc') for name in source.namelist())
    with rasterio.open(raster) as source:
        if (source.transform != from_origin(west, north, 1, 1) or source.shape != (TILE_SIZE, TILE_SIZE)
                or source.dtypes != ('float32',) or source.count != 1 or source.nodata is None):
            raise ValueError(f'{member} does not have the expected native elevation grid.')
        data = source.read(1, masked=True)
        valid = ~np.ma.getmaskarray(data) & np.isfinite(data.data)
        values = np.where(valid, data.data, NODATA).astype(np.float32)
        details = {**tile, 'archive': archive.name, 'archive_sha256': sha256(archive.read_bytes()).hexdigest(),
                   'archive_bytes': archive.stat().st_size, 'dtm_member': member,
                   'also_has_dsm': has_dsm, 'flight_date': metadata.findtext('datesFlown'),
                   'original_nodata': source.nodata, 'valid_pixels': int(valid.sum()),
                   'native_resolution_m': 1, 'verified_crs_epsg': 2157}
    raster.unlink()
    return {'dtm': values}, details


def coverage_join(block, dtm):
    west, _, _, north = block['bounds_itm']
    joined = []
    for site in block['interior']:
        row = int(north - site['northing'])
        col = int(site['easting'] - west)
        tol = CONTROL_HALF_WINDOW_M
        window = dtm[row - tol:row + tol, col - tol:col + tol]
        fraction = float(np.mean(window != NODATA))
        covered = fraction >= MIN_VALID_FRACTION and bool(dtm[row, col] != NODATA)
        joined.append({'id': site['id'], 'class': site['class'], 'terrain_fraction': fraction,
                       'eligible': covered, 'extant_description': site['extant_description']})
    return joined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'inputs' / 'holdout')
    parser.add_argument('--grading', type=Path, help='Private registry-derived pre-screen JSON.')
    parser.add_argument('--prior-terrain', type=Path, default=ROOT / 'inputs' / 'terrain_manifest.json')
    parser.add_argument('--bounds-itm', type=int, nargs=4, help='Rebuild the already frozen block.')
    args = parser.parse_args()
    raw = args.output / 'raw'
    raw.mkdir(parents=True, exist_ok=True)
    grade_path = args.grading or args.output / 'selection_grade.json'
    entries = json.loads(grade_path.read_text(encoding='utf-8-sig'))
    prior = json.loads(args.prior_terrain.read_text(encoding='utf-8'))['bounds_itm']
    index = args.output / 'gsi_2016_roscommon_tiles.json'
    candidates = candidate_blocks(fetch_tile_index(index), entries, prior)
    if args.bounds_itm:
        candidates = [block for block in candidates if block['bounds_itm'] == args.bounds_itm]

    attempts = []
    for block in candidates:
        if block['nominal_extant'] < MIN_EXTANT:
            break
        with ThreadPoolExecutor(max_workers=4) as pool:
            archives = list(pool.map(lambda tile: fetch_archive(tile, raw), block['tiles']))
        with TemporaryDirectory(prefix='gsi-holdout-') as tmp:
            arrays, sources = zip(*(read_elevation(tile, archive, Path(tmp))
                                    for tile, archive in zip(block['tiles'], archives, strict=True)))
        dtm = mosaic(block, arrays, 'dtm')
        valid = dtm != NODATA
        area_km2 = int(valid.sum()) / 1e6
        joined = coverage_join(block, dtm)
        covered_extant = sum(site['eligible'] and site['extant_description'] for site in joined)
        attempts.append({'bounds_itm': block['bounds_itm'], 'valid_km2': area_km2,
                         'provisional_extant_raths': covered_extant})
        print(f"Block {block['bounds_itm']}: {area_km2:.3f} km² valid", flush=True)
        if covered_extant < MIN_EXTANT or not MIN_VALID_KM2 <= area_km2 <= MAX_VALID_KM2:
            continue

        write_raster(args.output / 'dtm.tif', dtm, block['bounds_itm'])
        write_validity(args.output / 'dtm_valid.tif', valid, block['bounds_itm'])
        write_json(args.output / 'terrain_manifest.json', {
            'survey': 'Geological Survey Ireland / Discovery Programme / DCHG Roscommon, 2016',
            'coverage_service': HOLDOUT_COVERAGE, 'coverage_query': HOLDOUT_QUERY,
            'coverage_sha256': sha256(index.read_bytes()).hexdigest(), 'crs_epsg': 2157,
            'bounds_itm': block['bounds_itm'], 'prior_bounds_itm': prior,
            'excluded_prior_halo_m': SEPARATION_MARGIN_M, 'vertical_datum': 'Malin Head',
            'resolution_m': 1, 'shape_rows_cols': list(dtm.shape), 'nodata': NODATA,
            'valid_terrain_pixels': int(valid.sum()), 'valid_terrain_km2': area_km2,
            'dtm': 'dtm.tif', 'validity_mask': 'dtm_valid.tif',
            'dtm_sha256': sha256((args.output / 'dtm.tif').read_bytes()).hexdigest(),
            'source_tiles': list(sources), 'attribution': ATTRIBUTION,
        })
        write_json(args.output / 'selection_coverage.json', {
            'bounds_itm': block['bounds_itm'], 'private_selection_evidence': True,
            'minimum_control_coverage_fraction': MIN_VALID_FRACTION,
            'window_half_width_m': CONTROL_HALF_WINDOW_M, 'block_edge_margin_m': EDGE_MARGIN,
            'attempts': attempts, 'covered_control_checks': joined,
            'input_grading_sha256': sha256(grade_path.read_bytes()).hexdigest(),
            'choice': 'First complete 2×2 with qualifying coverage, ordered by independently '
                      'documented extant rath count, statutory subset count and southwest coordinates.',
        })
        return
    raise RuntimeError(f'No eligible independent holdout block. Coverage checks: {attempts}')


if __name__ == '__main__':
    main()
