"""Select one Roscommon GSI tile block from registry coverage and assemble its elevation mosaic."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from urllib.parse import urlparse

import numpy as np
import py7zr
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_origin
from rasterio.windows import Window
import requests


ROOT = Path(__file__).resolve().parent
COVERAGE = ('https://gsi.geodata.gov.ie/server/rest/services/Lidar/'
            'IE_GSI_LiDAR_Coverage_GSI_Phase2_IE26_ITM/FeatureServer/12')
COVERAGE_QUERY = {'f': 'json', 'where': "upper(COUNTY) LIKE '%ROSCOMMON%' AND RESOLUTION = 1",
                  'outFields': '*', 'outSR': 2157}
REGISTRY = 'https://services-eu1.arcgis.com/HyjXgkV6KGMSF3jt/arcgis/rest/services/SMR/FeatureServer/0'
CRS_ITM = CRS.from_epsg(2157)
TILE_SIZE = 2000
EDGE_MARGIN = 100
CONTROL_HALF_WINDOW = 60
CONTROL_VALID_FRACTION = 0.95
MIN_CONTROLS = 5
NODATA = -32767
ATTRIBUTION = ('Contains Irish Public Sector Data (Geological Survey Ireland) licensed under a '
               'Creative Commons Attribution 4.0 International (CC BY 4.0) licence.')


def write_json(path, value):
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def coverage_tiles(path):
    if not path.exists():
        response = requests.get(f'{COVERAGE}/query', params=COVERAGE_QUERY, timeout=40)
        response.raise_for_status()
        data = response.json()
        if 'error' in data or data.get('exceededTransferLimit'):
            raise RuntimeError('Unable to obtain the full GSI Roscommon tile list.')
        write_json(path, data)
    else:
        data = json.loads(path.read_text(encoding='utf-8-sig'))
    if data['spatialReference']['wkid'] != 2157:
        raise ValueError('GSI coverage is not Irish Transverse Mercator.')

    tiles = {}
    for feature in data['features']:
        attributes = feature['attributes']
        x, y = zip(*feature['geometry']['rings'][0])
        left, bottom = int(min(x)), int(min(y))
        if max(x) - left != TILE_SIZE or max(y) - bottom != TILE_SIZE:
            raise ValueError('Unexpected GSI coverage tile extent.')
        if attributes['RESOLUTION'] != 1 or (left, bottom) in tiles:
            raise ValueError('Unexpected resolution or duplicate GSI coverage tile.')
        tiles[left, bottom] = {
            'name': attributes['DATA_NAME'], 'url': attributes['DATA_URL'],
            'date_captured': attributes['DATECAPTUR'], 'county': attributes['COUNTY'],
            'object_id': attributes['OBJECTID'], 'rms_error': attributes['RMS_ERROR'],
            'bounds_itm': [left, bottom, left + TILE_SIZE, bottom + TILE_SIZE],
        }
    return tiles


def candidate_blocks(tiles, registry):
    forts = [s for s in registry if s['location_status'].casefold() == 'located'
             and s['class'].casefold().startswith('ringfort -')]
    candidates = []
    for size in (2, 3):
        for west, south in sorted(tiles):
            keys = [(west + i * TILE_SIZE, south + j * TILE_SIZE)
                    for i in range(size) for j in range(size)]
            if not all(key in tiles for key in keys):
                continue
            east, north = west + size * TILE_SIZE, south + size * TILE_SIZE
            inside = sorted((site for site in forts
                             if west + EDGE_MARGIN <= site['easting'] < east - EDGE_MARGIN
                             and south + EDGE_MARGIN <= site['northing'] < north - EDGE_MARGIN),
                            key=lambda site: site['id'])
            candidates.append({'size': size, 'bounds_itm': [west, south, east, north],
                               'controls': inside, 'tiles': [tiles[key] for key in keys]})
    return sorted(candidates, key=lambda block: (block['size'], -len(block['controls']), block['bounds_itm']))


def planned_block(tiles, registry, plan):
    names = set(plan['tiles'])
    keys = {key for key, tile in tiles.items() if tile['name'] in names}
    if not 4 <= len(keys) <= 6 or len(keys) != len(names):
        raise ValueError('The plan must reference four to six distinct Roscommon tiles.')
    connected = {min(keys)}
    while True:
        adjacent = {(x + dx, y + dy) for x, y in connected
                    for dx, dy in ((0, TILE_SIZE), (0, -TILE_SIZE), (TILE_SIZE, 0), (-TILE_SIZE, 0))}
        joined = connected | (adjacent & keys)
        if joined == connected:
            break
        connected = joined
    if connected != keys:
        raise ValueError('The terrain plan must use one edge-connected tile block.')

    west, south = min(x for x, _ in keys), min(y for _, y in keys)
    east, north = max(x for x, _ in keys) + TILE_SIZE, max(y for _, y in keys) + TILE_SIZE
    controls = sorted((site for site in registry
                       if site['location_status'].casefold() == 'located'
                       and site['class'].casefold().startswith('ringfort -')
                       and west + EDGE_MARGIN <= site['easting'] < east - EDGE_MARGIN
                       and south + EDGE_MARGIN <= site['northing'] < north - EDGE_MARGIN
                       and (int(site['easting']) // TILE_SIZE * TILE_SIZE,
                            int(site['northing']) // TILE_SIZE * TILE_SIZE) in keys),
                      key=lambda site: site['id'])
    return {'size': None, 'bounds_itm': [west, south, east, north], 'controls': controls,
            'tiles': [tiles[key] for key in sorted(keys)]}


def fetch_archive(tile, cache):
    url = urlparse(tile['url'])
    if url.scheme != 'https' or url.hostname != 'gsi.geodata.gov.ie':
        raise ValueError('Unexpected GSI archive host or protocol.')
    archive = cache / f"{tile['name']}.7z"
    if not archive.exists():
        temporary = archive.with_suffix('.download')
        with requests.get(tile['url'], stream=True, timeout=(15, 90)) as response:
            response.raise_for_status()
            with temporary.open('wb') as target:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    target.write(chunk)
        with temporary.open('rb') as downloaded:
            signature = downloaded.read(6)
        if signature != b"7z\xbc\xaf'\x1c":
            raise ValueError(f"Invalid GSI 7z archive for {tile['name']}.")
        temporary.replace(archive)
    return archive


def tile_rasters(tile, archive, scratch):
    with py7zr.SevenZipFile(archive, 'r') as source:
        files = [filename for filename in source.getnames()
                 if PurePosixPath(filename).suffix.casefold() in {'.tif', '.tiff'}]
        if len(files) == 1:
            dtm = files[0]
        else:
            candidates = [name for name in files if 'dtm' in PurePosixPath(name).stem.casefold()]
            if len(candidates) != 1:
                raise ValueError(f"Cannot identify the bare-earth source in {archive.name}.")
            dtm = candidates[0]
        dsms = [name for name in files if 'dsm' in PurePosixPath(name).stem.casefold()]
        members = {'dtm': dtm}
        if len(dsms) == 1:
            members['dsm'] = dsms[0]
        for name in members.values():
            path = PurePosixPath(name)
            if path.is_absolute() or '..' in path.parts or '\\' in name or ':' in name:
                raise ValueError('Unexpected archive member path.')
        source.extract(path=scratch, targets=list(members.values()))

    rasters = {}
    details = {'archive': archive.name, 'archive_bytes': archive.stat().st_size,
               'archive_sha256': sha256(archive.read_bytes()).hexdigest(), 'products': {}}
    for product, name in members.items():
        raster = scratch / name
        west, south, east, north = tile['bounds_itm']
        with rasterio.open(raster) as source:
            if (source.crs != CRS_ITM or source.transform != from_origin(west, north, 1, 1)
                    or source.shape != (TILE_SIZE, TILE_SIZE) or source.count != 1
                    or source.dtypes != ('float32',) or source.nodata is None):
                raise ValueError(f"Unexpected CRS, georeferencing or elevation type in {name}.")
            values = source.read(1, masked=True)
            valid = ~np.ma.getmaskarray(values) & np.isfinite(values.data)
            array = np.where(valid, values.data, NODATA).astype(np.float32)
            rasters[product] = array
            details['products'][product] = {
                'member': name, 'source_nodata': source.nodata, 'valid_pixels': int(valid.sum()),
                'source_min_m': float(array[valid].min()), 'source_max_m': float(array[valid].max()),
                'area_or_point': source.tags().get('AREA_OR_POINT'),
            }
    return rasters, details


def mosaic(block, tile_arrays, product):
    west, south, east, north = block['bounds_itm']
    output = np.full((north - south, east - west), NODATA, dtype=np.float32)
    for tile, arrays in zip(block['tiles'], tile_arrays, strict=True):
        left, _, _, top = tile['bounds_itm']
        row, column = north - top, left - west
        output[row:row + TILE_SIZE, column:column + TILE_SIZE] = arrays[product]
    return output


def check_control_coverage(block, dtm):
    west, _, _, north = block['bounds_itm']
    rows = []
    for site in block['controls']:
        row = int(north - site['northing'])
        column = int(site['easting'] - west)
        left, right = column - CONTROL_HALF_WINDOW, column + CONTROL_HALF_WINDOW
        top, bottom = row - CONTROL_HALF_WINDOW, row + CONTROL_HALF_WINDOW
        valid = float(np.mean(dtm[top:bottom, left:right] != NODATA))
        covered = valid >= CONTROL_VALID_FRACTION and bool(dtm[row, column] != NODATA)
        rows.append({'id': site['id'], 'class': site['class'], 'terrain_fraction': valid,
                     'eligible': covered})
    return rows


def write_raster(path, data, bounds):
    temporary = path.with_suffix('.tmp.tif')
    west, _, _, north = bounds
    with rasterio.open(temporary, 'w', driver='GTiff', count=1, dtype='float32',
                       height=data.shape[0], width=data.shape[1], crs=CRS_ITM,
                       transform=from_origin(west, north, 1, 1), nodata=NODATA,
                       tiled=True, compress='deflate', predictor=3) as output:
        output.write(data, 1)
        output.update_tags(AREA_OR_POINT='Point', SOURCE_ATTRIBUTION=ATTRIBUTION,
                           VERTICAL_DATUM='Malin Head')
    with rasterio.open(temporary) as check:
        if (list(check.bounds) != bounds or check.crs != CRS_ITM or check.shape != data.shape
                or not np.array_equal(data, check.read(1, window=Window(0, 0, *data.shape[::-1])))):
            raise RuntimeError('Written elevation mosaic does not match its source grid and values.')
    temporary.replace(path)


def write_validity(path, valid, bounds):
    temporary = path.with_suffix('.tmp.tif')
    west, _, _, north = bounds
    with rasterio.open(temporary, 'w', driver='GTiff', count=1, dtype='uint8',
                       height=valid.shape[0], width=valid.shape[1], crs=CRS_ITM,
                       transform=from_origin(west, north, 1, 1),
                       tiled=True, compress='deflate', nbits=1) as output:
        output.write(valid.astype(np.uint8), 1)
        output.update_tags(AREA_OR_POINT='Point', SOURCE_ATTRIBUTION=ATTRIBUTION,
                           VALUES='1 = valid elevation, 0 = no elevation supplied')
    with rasterio.open(temporary) as check:
        if list(check.bounds) != bounds or check.crs != CRS_ITM or not np.array_equal(valid, check.read(1)):
            raise RuntimeError('Written coverage mask does not match the valid elevation pixels.')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=ROOT / 'inputs')
    parser.add_argument('--registry', type=Path, help='Local compact live SMR registry JSON in ITM.')
    parser.add_argument('--plan', type=Path, help='Frozen edge-connected tile subset and extant controls.')
    args = parser.parse_args()
    args.inputs.mkdir(parents=True, exist_ok=True)
    registry_path = args.registry or args.inputs / 'roscommon_smr_points.json'
    registry = json.loads(registry_path.read_text(encoding='utf-8-sig'))
    tile_path = args.inputs / 'gsi_roscommon_tiles.json'
    tiles = coverage_tiles(tile_path)
    candidates = candidate_blocks(tiles, registry)
    plan = json.loads(args.plan.read_text(encoding='utf-8-sig')) if args.plan else None
    evaluations = [planned_block(tiles, registry, plan)] if plan else candidates
    cache = args.inputs / 'raw'
    cache.mkdir(exist_ok=True)

    tried = []
    for block in evaluations:
        if len(block['controls']) < MIN_CONTROLS:
            continue
        with ThreadPoolExecutor(max_workers=4) as pool:
            archives = list(pool.map(lambda tile: fetch_archive(tile, cache), block['tiles']))
        arrays, sources = [], []
        with TemporaryDirectory(prefix='gsi-terrain-') as temp:
            for tile, archive in zip(block['tiles'], archives, strict=True):
                result, details = tile_rasters(tile, archive, Path(temp))
                arrays.append(result)
                sources.append({**tile, **details})
        dtm = mosaic(block, arrays, 'dtm')
        controls = check_control_coverage(block, dtm)
        eligible = sum(bool(site['eligible']) for site in controls)
        eligible_ids = {site['id'] for site in controls if site['eligible']}
        tried.append({'bounds_itm': block['bounds_itm'], 'size': block['size'],
                      'interior_ringforts': len(controls), 'eligible_covered_ringforts': eligible})
        print(f"Block {block['bounds_itm']} has {eligible}/{len(controls)} eligible ringfort controls", flush=True)
        if eligible < MIN_CONTROLS:
            continue
        if plan and not set(plan['extant_controls']) <= eligible_ids:
            raise RuntimeError('A frozen extant control is missing adequate terrain coverage.')

        write_raster(args.inputs / 'dtm.tif', dtm, block['bounds_itm'])
        has_dsm = all('dsm' in tile for tile in arrays)
        if has_dsm:
            write_raster(args.inputs / 'dsm.tif', mosaic(block, arrays, 'dsm'), block['bounds_itm'])
        valid = dtm != NODATA
        write_validity(args.inputs / 'dtm_valid.tif', valid, block['bounds_itm'])
        manifest = {
            'coverage_service': COVERAGE, 'coverage_query': COVERAGE_QUERY,
            'coverage_sha256': sha256(tile_path.read_bytes()).hexdigest(), 'registry_service': REGISTRY,
            'registry_sha256': sha256(registry_path.read_bytes()).hexdigest(),
            'tile_size_m': TILE_SIZE, 'crs_epsg': 2157, 'elevation_units': 'm', 'vertical_datum': 'Malin Head',
            'resolution_m': 1, 'attribution': ATTRIBUTION, 'bounds_itm': block['bounds_itm'],
            'block_size_tiles': block['size'], 'tile_count': len(block['tiles']),
            'nominal_tile_union_km2': len(block['tiles']) * TILE_SIZE**2 / 1e6,
            'size_of_scan_grid_km2': dtm.size / 1e6,
            'valid_terrain_pixels': int(valid.sum()), 'valid_terrain_km2': int(valid.sum()) / 1e6,
            'dtm': 'dtm.tif', 'dtm_sha256': sha256((args.inputs / 'dtm.tif').read_bytes()).hexdigest(),
            'validity_mask': 'dtm_valid.tif',
            'dsm': 'dsm.tif' if has_dsm else None, 'source_tiles': sources,
            'selection': {'edge_margin_m': EDGE_MARGIN, 'control_half_window_m': CONTROL_HALF_WINDOW,
                          'minimum_window_valid_fraction': CONTROL_VALID_FRACTION,
                          'minimum_ringforts': MIN_CONTROLS, 'frozen_plan': plan, 'attempts': tried,
                          'candidate_blocks': [{'size': item['size'], 'bounds_itm': item['bounds_itm'],
                                                'interior_ringforts': len(item['controls'])}
                                               for item in candidates], 'covered_control_checks': controls},
        }
        write_json(args.inputs / 'terrain_manifest.json', manifest)
        print(f"Saved {dtm.shape[1]}×{dtm.shape[0]} 1 m elevation pixels, "
              f"{manifest['valid_terrain_km2']:.3f} km² valid; DSM present: {has_dsm}", flush=True)
        return

    raise RuntimeError(f'Found no tile block with {MIN_CONTROLS} adequately covered ringforts. Checks: {tried}')


if __name__ == '__main__':
    main()
