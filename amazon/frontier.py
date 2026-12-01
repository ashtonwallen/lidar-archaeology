"""Inventory a stratified sample of recent forest-loss patches for Sentinel-2 chips."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path
from zipfile import ZipFile

import ee
import numpy as np
from pyproj import CRS, Transformer
import requests
from scipy.ndimage import label, distance_transform_edt
import shapefile
from shapely import transform
from shapely.geometry import box, mapping, shape
from shapely.validation import make_valid

from composites import ROOT, SIZE, grid_for


HANSEN = 'UMD/hansen/global_forest_change_2025_v1_13'
GLAD = 'projects/glad/S2alert'
GAUL = 'FAO/GAUL/2025'
IBGE = ('https://geoftp.ibge.gov.br/informacoes_ambientais/estudos_ambientais/biomas/'
        'vetores/2025_Biomas-e-Sistema-Costeiro-Marinho-do-Brasil-1-250000_shp.zip')
START_2026, END_2026 = date(2026, 1, 1), date(2026, 8, 1)
GRID_PROJECTIONS = {'labrea': 'EPSG:32720', 'boca': 'EPSG:32719', 'apui': 'EPSG:32721',
                    'ro': 'EPSG:32720', 'mt': 'EPSG:32721', 'pando': 'EPSG:32719',
                    'beni': 'EPSG:32720', 'lapaz': 'EPSG:32719'}
GRID_SCALE = 240
YEARS = (2026, 2025, 2024, 2023)
MASK_RESOLUTION = 10
MIN_HA = 1.2
MIN_SPAN_M = 100
MIN_INTERIOR_WIDTH_M = 100
SEED = 20261201


def save_json(path, value):
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    temporary.replace(path)


def amazon_biome(output):
    cache = output / 'ibge_biome_mt_window.json'
    if cache.exists():
        return json.loads(cache.read_text(encoding='utf-8'))
    response = requests.get(IBGE, timeout=45)
    response.raise_for_status()
    with ZipFile(BytesIO(response.content)) as archive:
        member = next(name[:-4] for name in archive.namelist() if name.endswith('.shp'))
        with shapefile.Reader(
            shp=BytesIO(archive.read(member + '.shp')),
            dbf=BytesIO(archive.read(member + '.dbf')),
            shx=BytesIO(archive.read(member + '.shx')),
            encoding='utf-8',
        ) as reader:
            feature = next(item.shape for item in reader.iterShapeRecords()
                           if item.record['CD_BIOMA'] == '1')
        projection = CRS.from_wkt(archive.read(member + '.prj').decode())
    to_wgs84 = Transformer.from_crs(projection, 4326, always_xy=True)
    biome = transform(make_valid(shape(feature.__geo_interface__)), to_wgs84.transform,
                      interleaved=False)
    clipped = biome.intersection(box(-63, -13, -48, -6)).simplify(0.001, preserve_topology=True)
    result = {'source': IBGE, 'sha256': hashlib.sha256(response.content).hexdigest(),
              'source_layer': member, 'simplify_degrees': 0.001, 'geometry': mapping(clipped)}
    save_json(cache, result)
    return result


def zones(output):
    states = ee.FeatureCollection(f'{GAUL}/level1')
    am = ee.FeatureCollection(f'{GAUL}/level2').filter(ee.Filter.eq('ISO3_CODE', 'BRA')).filter(
        ee.Filter.eq('GAUL1_NAME', 'Amazonas'))

    def state(country, name):
        return states.filter(ee.Filter.eq('ISO3_CODE', country)).filter(
            ee.Filter.eq('GAUL1_NAME', name)).geometry(30)

    biome = ee.Geometry(amazon_biome(output)['geometry'], proj='EPSG:4326', geodesic=False)
    north_mt = state('BRA', 'Mato Grosso').intersection(biome, maxError=30)
    north_bo = ee.Geometry.Rectangle([-72, -14, -56, -8], geodesic=False)
    return [
        ('labrea', 'Lábrea', am.filter(ee.Filter.eq('GAUL2_NAME', 'Lábrea')).geometry(30)),
        ('boca', 'Boca do Acre', am.filter(ee.Filter.eq('GAUL2_NAME', 'Boca Do Acre')).geometry(30)),
        ('apui', 'Apuí', am.filter(ee.Filter.eq('GAUL2_NAME', 'Apuí')).geometry(30)),
        ('ro', 'Rondônia', state('BRA', 'Rondônia')),
        ('mt', 'Northern Mato Grosso', north_mt),
        ('pando', 'Bolivia — Pando', state('BOL', 'Pando')),
        ('beni', 'Bolivia — Northern Beni', state('BOL', 'Beni').intersection(north_bo, maxError=30)),
        ('lapaz', 'Bolivia — Northern La Paz', state('BOL', 'La Paz').intersection(north_bo, maxError=30)),
    ]


def loss_layers():
    gfc = ee.Image(HANSEN)
    year = gfc.select('lossyear')
    baseline_forest = gfc.select('treecover2000').gte(30).And(gfc.select('datamask').eq(1))
    dates = ee.Image(f'{GLAD}/alertDate')
    confidence = ee.Image(f'{GLAD}/alert')
    origin = date(2018, 12, 31)
    confirmed = confidence.gte(2).And(dates.gte((START_2026 - origin).days))
    confirmed = confirmed.And(dates.lt((END_2026 - origin).days))
    return {**{y: year.eq(y - 2000).And(baseline_forest).unmask(0) for y in (2023, 2024, 2025)},
            2026: confirmed.unmask(0)}


def sample_zone(zone, layers, count, output):
    short, region, geometry = zone
    projection = GRID_PROJECTIONS[short]
    path = output / f'sample_{short}_{count}.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))
    coded = ee.Image.constant(0).toByte()
    for year in reversed(YEARS):
        indicator = layers[year].reproject(projection, scale=GRID_SCALE)
        coded = coded.where(indicator, year - 2000)
    coded = coded.rename('loss').reproject(projection, scale=GRID_SCALE)
    histogram = coded.reduceRegion(
        reducer=ee.Reducer.frequencyHistogram(), geometry=geometry, crs=projection,
        scale=GRID_SCALE, maxPixels=10_000_000, tileScale=4).get('loss')
    seeds = coded.selfMask().stratifiedSample(
        numPoints=count, classBand='loss', region=geometry, projection=projection,
        scale=GRID_SCALE, seed=SEED, tileScale=4, geometries=True)
    def sample_row(feature):
        point = ee.Feature(feature).geometry().transform('EPSG:4326', 1)
        return ee.List([ee.Feature(feature).get('loss'), point.coordinates()])

    result = ee.Dictionary({
        'grid_histogram': histogram, 'bounds': geometry.bounds(100).coordinates(),
        'sample': seeds.toList(count * len(YEARS)).map(sample_row),
    }).getInfo()
    result.update({'region': region, 'zone': short, 'count_requested_per_year': count})
    save_json(path, result)
    print(f'{short}: sampled {len(result["sample"])} loss points', flush=True)
    return result


def read_clearing_chip(record, geometry, source):
    epsg, west, north = grid_for(record)
    data = ee.data.computePixels({
        'expression': source.clip(geometry).unmask(0).toByte().rename('loss'),
        'fileFormat': 'NUMPY_NDARRAY',
        'grid': {
            'dimensions': {'width': SIZE // MASK_RESOLUTION, 'height': SIZE // MASK_RESOLUTION},
            'crsCode': epsg,
            'affineTransform': {
                'scaleX': MASK_RESOLUTION, 'scaleY': -MASK_RESOLUTION, 'shearX': 0, 'shearY': 0,
                'translateX': west, 'translateY': north,
            },
        },
    })
    array = data if isinstance(data, np.ndarray) else np.load(BytesIO(data), allow_pickle=False)
    observed = array['loss'] == 1
    labels, count = label(observed, structure=np.ones((3, 3)))
    if count == 0:
        return None
    transformer = Transformer.from_crs(4326, epsg, always_xy=True)
    east, northing = transformer.transform(record['longitude'], record['latitude'])
    row = math.floor((north - northing) / MASK_RESOLUTION)
    column = math.floor((east - west) / MASK_RESOLUTION)
    component = labels[row, column]
    if component == 0:
        _, nearest = distance_transform_edt(~observed, return_indices=True)
        nearest_row, nearest_column = nearest[:, row, column]
        if math.hypot(nearest_row - row, nearest_column - column) > 3:
            return None
        component = labels[nearest_row, nearest_column]
    mask = labels == component
    rows, columns = np.nonzero(mask)
    pixels = len(rows)
    area_ha = pixels * MASK_RESOLUTION**2 / 10_000
    spans = [(indices.max() - indices.min() + 1) * MASK_RESOLUTION for indices in (rows, columns)]
    interior_width_m = round(2 * distance_transform_edt(np.pad(mask, 1)).max() * MASK_RESOLUTION)
    if area_ha < MIN_HA or min(spans) < MIN_SPAN_M or interior_width_m < MIN_INTERIOR_WIDTH_M:
        return None
    edge = any(axis.min() == 0 or axis.max() == mask.shape[0] - 1 for axis in (rows, columns))
    return mask, {'clearing_pixels': pixels, 'clearing_area_ha': area_ha,
                  'span_m': [int(n) for n in spans], 'interior_width_m': interior_width_m,
                  'patch_reaches_chip_edge': edge}


def pick_samples(samples, geometries, layers, output, quota, workers, max_attempts):
    selected = []
    occupied = set()
    strata = []
    attempts = Counter()
    failures = Counter()
    for year in YEARS:
        for sample in samples:
            short = sample['zone']
            table = [coord for code, coord in sample['sample'] if code == year - 2000]
            seeded_order = sorted(table, key=lambda point: hashlib.sha256(
                f'{SEED}:{short}:{year}:{point}'.encode()).digest())
            strata.append((short, sample['region'], year, iter(seeded_order)))

    totals = Counter()
    with ThreadPoolExecutor(max_workers=workers) as executor:
        while True:
            batch = []
            for short, region, year, candidates in strata:
                key = (short, year)
                if totals[key] >= quota or attempts[key] >= max_attempts:
                    continue
                point = next(candidates, None)
                if point is None:
                    continue
                attempts[key] += 1
                longitude, latitude = point
                record = {'id': f'{short}-{year}-{attempts[key]:02d}', 'longitude': longitude,
                          'latitude': latitude, 'region': region, 'zone': short, 'loss_year': year,
                          'clearing_source': HANSEN if year < 2026 else f'{GLAD}/alertDate'}
                grid = grid_for(record)
                if grid in occupied:
                    continue
                occupied.add(grid)
                pending = executor.submit(read_clearing_chip, record, geometries[short], layers[year])
                batch.append((key, record, pending))
            if not batch:
                break
            for key, record, pending in batch:
                try:
                    result = pending.result()
                except ee.EEException as error:
                    failures[key] += 1
                    print(f'{record["id"]}: EE mask request failed ({type(error).__name__})', flush=True)
                    continue
                if result is None:
                    continue
                mask, metrics = result
                path = Path('masks') / f'{record["id"]}.npz'
                temporary = (output / path).with_suffix('.tmp.npz')
                np.savez_compressed(temporary, clearing=mask)
                temporary.replace(output / path)
                record.update(metrics)
                record['mask_path'] = path.as_posix()
                selected.append(record)
                totals[key] += 1
            save_json(output / 'inventory.json', selected)
            print(f'Accepted {len(selected)} clearing chips after {sum(attempts.values())} points', flush=True)
    return selected, attempts, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=ROOT / 'out' / 'frontier')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--quota', type=int, default=4, help='Target chips per zone and loss year.')
    parser.add_argument('--max-attempts', type=int, default=16, help='Maximum mask requests per stratum.')
    parser.add_argument('--project', required=True)
    parser.add_argument('--zone', action='append', help='Limit to a zone code, repeatable.')
    args = parser.parse_args()
    if min(args.quota, args.workers, args.max_attempts) < 1:
        parser.error('Quota, workers, and max attempts must be positive.')
    (args.output / 'masks').mkdir(parents=True, exist_ok=True)
    ee.Initialize(project=args.project)
    layers = loss_layers()
    all_zones = zones(args.output)
    selected_zones = [zone for zone in all_zones if not args.zone or zone[0] in args.zone]
    if args.zone and set(args.zone) != {zone[0] for zone in selected_zones}:
        parser.error('Unknown zone.')
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = [pool.submit(sample_zone, zone, layers, max(24, args.max_attempts), args.output)
                   for zone in selected_zones]
        sampled = [job.result() for job in pending]
    geometries = {key: geometry for key, _, geometry in selected_zones}
    selected, attempts, failures = pick_samples(
        sampled, geometries, layers, args.output, args.quota, args.workers, args.max_attempts)
    accepted = Counter((row['zone'], row['loss_year']) for row in selected)
    strata = []
    for row in sampled:
        grid = row['grid_histogram']
        for year in YEARS:
            key = (row['zone'], year)
            strata.append({'zone': row['zone'], 'region': row['region'], 'loss_year': year,
                           'bounds_wgs84': row['bounds'],
                           'estimated_loss_km2': round(grid.get(str(year - 2000), 0) * GRID_SCALE**2 / 1e6, 2),
                           'sampled_loss_points': sum(y == year - 2000 for y, _ in row['sample']),
                           'zone_grid_km2': round(sum(grid.values()) * GRID_SCALE**2 / 1e6, 2),
                           'points_examined': attempts[key], 'mask_failures': failures[key],
                           'chips_selected': accepted[key]})
    summary = {'hansen': HANSEN, 'hansen_tree_cover_2000_min_pct': 30,
               'glad': GLAD, 'glad_date_start': str(START_2026), 'glad_date_end_exclusive': str(END_2026),
               'glad_alert_confidence_min': 2, 'boundaries': GAUL, 'ibge_biome': IBGE,
               'estimate_projections': GRID_PROJECTIONS, 'estimate_grid_m': GRID_SCALE,
               'estimated_area_method': 'Nearest-neighbor categorical grid at 240 m, approximate',
               'sampling_seed': SEED, 'sample_quota_per_zone_year': args.quota,
               'mask_min_area_ha': MIN_HA, 'mask_min_span_m': MIN_SPAN_M,
               'mask_min_interior_width_m': MIN_INTERIOR_WIDTH_M,
               'chips_selected': len(selected), 'strata': strata}
    save_json(args.output / 'summary.json', summary)
    save_json(args.output / 'inventory.json', selected)
    print(f'Saved {len(selected)} clearing chips across {len(selected_zones)} zones', flush=True)


if __name__ == '__main__':
    main()
