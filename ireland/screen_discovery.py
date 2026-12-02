"""Remove possible register matches before creating the discovery shortlist."""

import argparse
import csv
import json
from pathlib import Path

from shapely.geometry import Point, shape
from shapely import make_valid
from shapely.strtree import STRtree

from detect import ROOT, sha256


BASELINE_SHA256 = 'a483e89018252e7a7b52d2110d0948ac86938689cebec56eadee15b404c15900'
MIN_POINT_RADIUS_M = 25
OUTER_POINT_PADDING_M = 10
ZONE_OVERLAP_FRACTION = 0.20


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def itm_point(east, north):
    point = Point(float(east), float(north))
    if not 200000 < point.x < 800000 or not 500000 < point.y < 1000000:
        raise ValueError('Expected Irish Transverse Mercator metres.')
    return point


def read_areas(path):
    areas = []
    for item in load_json(path)['features']:
        if item['geometry'] is None:
            continue
        geometry = make_valid(shape(item['geometry']))
        if geometry.is_empty or geometry.area <= 0:
            continue
        itm_point(*geometry.representative_point().coords[0])
        areas.append((geometry, str(item['properties']['id'])))
    return areas


def screen(ranked, points, areas, surveys=()):
    point_index = STRtree([point for point, _ in points])
    zone_index = STRtree([zone for zone, _ in areas])
    survey_index = STRtree([area for area, _ in surveys])
    result = []
    for row in ranked:
        center = itm_point(row['easting'], row['northing'])
        radius = max(float(row['radius_m']), float(row['ditch_radius_m']))
        point_limit = max(MIN_POINT_RADIUS_M, radius + OUTER_POINT_PADDING_M)
        footprint = center.buffer(radius)
        near = sorted((center.distance(points[i][0]), points[i][1])
                      for i in point_index.query(center, predicate='dwithin', distance=point_limit))
        overlaps = []
        for index in zone_index.query(footprint, predicate='intersects'):
            area, zone_id = areas[index]
            fraction = footprint.intersection(area).area / footprint.area
            if area.covers(center) or fraction >= ZONE_OVERLAP_FRACTION:
                overlaps.append((fraction, zone_id))
        overlaps.sort(reverse=True)
        prior = sorted(surveys[i][1] for i in survey_index.query(footprint, predicate='intersects'))
        status = 'unmatched'
        if prior:
            status = 'prior survey footprint'
        elif near or overlaps:
            status = 'possible register association'
        result.append(dict(row, discovery_screen=status,
                           point_search_radius_m=round(point_limit, 2),
                           nearest_point_id=near[0][1] if near else '',
                           nearest_point_m=round(near[0][0], 2) if near else '',
                           point_ids='|'.join(item[1] for item in near),
                           zone_ids='|'.join(item[1] for item in overlaps),
                           prior_survey_ids='|'.join(prior),
                           largest_zone_overlap=round(overlaps[0][0], 3) if overlaps else ''))
    return result


def save_csv(path, fields, rows):
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ranked', type=Path, default=ROOT / 'out/discovery/strict/ranked.csv')
    parser.add_argument('--dtm', type=Path, default=ROOT / 'inputs/discovery/dtm.tif')
    parser.add_argument('--register', type=Path, default=ROOT / 'inputs/discovery/register.json')
    parser.add_argument('--zones', type=Path, default=ROOT / 'inputs/discovery/zones.geojson')
    parser.add_argument('--survey-areas', type=Path, help='Prior study footprints in ITM GeoJSON with properties.id.')
    parser.add_argument('--output', type=Path, default=ROOT / 'out/discovery')
    parser.add_argument('--limit', type=int, choices=range(1, 13), default=12)
    args = parser.parse_args()
    meta = load_json(args.ranked.with_name('detector_metadata.json'))
    if (meta['detector_sha256'] != BASELINE_SHA256 or meta['ranked_sha256'] != sha256(args.ranked)
            or meta['dtm_sha256'] != sha256(args.dtm) or meta.get('dsm_sha256') is not None):
        raise ValueError('The discovery input or frozen DTM-only detector does not match the rank metadata.')
    with args.ranked.open(encoding='utf-8-sig', newline='') as file:
        reader = csv.DictReader(file)
        ranked = list(reader)
        fields = list(reader.fieldnames or [])
    points = [(itm_point(row['easting'], row['northing']), row['id']) for row in load_json(args.register)]
    areas = read_areas(args.zones)
    surveys = read_areas(args.survey_areas) if args.survey_areas else []
    screened = screen(ranked, points, areas, surveys)
    unmatched = [row for row in screened if row['discovery_screen'] == 'unmatched']
    output_fields = list(screened[0]) if screened else fields
    args.output.mkdir(parents=True, exist_ok=True)
    save_csv(args.output / 'register_screen.csv', output_fields, screened)
    save_csv(args.output / 'unmatched.csv', output_fields, unmatched[:args.limit])
    summary = {
        'valid_terrain_km2': meta['valid_pixels'] / 1_000_000,
        'coarse_proposals': meta['proposal_count'], 'ranked': len(ranked),
        'possible_register_associations': sum(row['discovery_screen'] == 'possible register association' for row in screened),
        'prior_survey_overlaps': sum(row['discovery_screen'] == 'prior survey footprint' for row in screened),
        'registry_points': len(points), 'registry_zones': len(areas),
        'unmatched': len(unmatched), 'shortlisted': min(args.limit, len(unmatched)),
        'detector_sha256': meta['detector_sha256'], 'dtm_sha256': meta['dtm_sha256'],
        'ranked_sha256': meta['ranked_sha256'],
        'register_sha256': sha256(args.register), 'zones_sha256': sha256(args.zones),
        'prior_surveys_sha256': sha256(args.survey_areas) if args.survey_areas else None,
    }
    (args.output / 'screen_summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(f"{summary['ranked']} ranked shapes, {summary['possible_register_associations']} possible register "
          f"associations, {summary['prior_survey_overlaps']} surveyed-area overlaps, "
          f"{summary['shortlisted']} unmatched shapes selected for review.")


if __name__ == '__main__':
    main()
