"""Compare two frozen detector outputs on the same independent terrain."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path

import rasterio

from detect import sha256, validate_raster
from evaluate import MIN_CONTROL_COVER, ROOT, interior_raths, near_records


LABELS = {'registered_rath', 'lookalike', 'other_archaeology', 'unresolved'}


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def load_ranks(folder, terrain_hash):
    table = folder / 'ranked.csv'
    meta = load_json(folder / 'detector_metadata.json')
    if meta['dtm_sha256'] != terrain_hash or meta['ranked_sha256'] != sha256(table):
        raise ValueError(f'Rank or terrain hash mismatch at {folder}.')
    if meta.get('dsm_sha256') is not None:
        raise ValueError('Both holdout variants must use the same DTM-only input.')
    with table.open(encoding='utf-8-sig', newline='') as file:
        ranked = list(csv.DictReader(file))
    if [int(row['rank']) for row in ranked] != list(range(1, len(ranked) + 1)):
        raise ValueError(f'Expected consecutive ranks at {folder}.')
    return ranked, meta


def cohort(register, holdout, calibration):
    with rasterio.open(holdout) as dtm, rasterio.open(calibration) as original:
        validate_raster(dtm, None)
        validate_raster(original, None)
        new, old = dtm.bounds, original.bounds
        separation = max(new.left - old.right, old.left - new.right,
                         new.bottom - old.top, old.bottom - new.top)
        if separation <= 0:
            raise ValueError('The holdout and development raster extents must be disjoint.')
        assessed = interior_raths(dtm, register)
    recorded_positives = {site['id'] for site in register if site.get('pilot_positive')}
    positives = {site['id']: cover for site, cover in assessed
                 if site.get('pilot_positive') and cover >= MIN_CONTROL_COVER}
    if positives.keys() != recorded_positives:
        raise ValueError('A frozen positive lacks sufficient terrain coverage or is outside the block.')
    return positives, separation


def report_variant(rows, metadata, register, positives, limit):
    associations = near_records(rows, register)
    recovered = {row['register_id']: int(row['rank']) for row in associations
                 if row['register_id'] in positives and row['register_association'] == 'rath proximity'}
    names = ('rank', 'register_id', 'register_class', 'register_distance_m', 'register_association')
    return {
        'detector_sha256': metadata['detector_sha256'],
        'ranked_sha256': metadata['ranked_sha256'],
        'coarse_proposals': metadata['proposal_count'],
        'retained': len(rows),
        'control_ranks': {site_id: recovered.get(site_id) for site_id in positives},
        'controls_matched': len(recovered),
        'controls_in_first_12': sum(rank <= limit for rank in recovered.values()),
        'top': [{key: row[key] for key in names} for row in associations[:limit]],
    }


def apply_review(summary, trail, limit, register):
    labels = load_json(trail)
    expected = list(range(1, limit + 1))
    if sorted(item['rank'] for item in labels) != expected:
        raise ValueError('The review must classify each shortlisted rank exactly once.')
    if any(item['label'] not in LABELS or not item.get('evidence') for item in labels):
        raise ValueError('Each reviewed rank needs a supported label and an evidence note.')
    rath_ids = [item.get('register_id') for item in labels if item['label'] == 'registered_rath']
    recorded_raths = {site['id'] for site in register
                      if site['class'].strip().casefold() == 'ringfort - rath'}
    if not set(rath_ids) <= recorded_raths or len(set(rath_ids)) != len(rath_ids):
        raise ValueError('Each corroborated rath must have a distinct public register ID.')
    summary['review_counts'] = dict(Counter(row['label'] for row in labels))
    summary['verified_registered_raths'] = len(rath_ids)
    summary['gate_passed'] = len(rath_ids) >= 3 and len(rath_ids) > summary['review_counts'].get('lookalike', 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--baseline', type=Path, default=ROOT / 'out/holdout/baseline')
    parser.add_argument('--bank-first', type=Path, default=ROOT / 'out/holdout/bank_first')
    parser.add_argument('--dtm', type=Path, default=ROOT / 'inputs/holdout/dtm.tif')
    parser.add_argument('--calibration-dtm', type=Path, default=ROOT / 'inputs/dtm.tif')
    parser.add_argument('--register', type=Path, default=ROOT / 'inputs/holdout/register.json')
    parser.add_argument('--freeze', type=Path, default=ROOT / 'out/holdout/freeze.json')
    parser.add_argument('--review', type=Path, help='Private JSON review with rank, label, evidence and register ID.')
    parser.add_argument('--output', type=Path, default=ROOT / 'out/holdout/comparison.json')
    args = parser.parse_args()
    digest = sha256(args.dtm)
    frozen = load_json(args.freeze)
    register_digest = sha256(args.register)
    if frozen['holdout_dtm_sha256'] != digest or frozen['holdout_register_sha256'] != register_digest:
        raise ValueError('The frozen holdout input checksums have changed.')
    register = load_json(args.register)
    positives, separation = cohort(register, args.dtm, args.calibration_dtm)
    result = {'holdout_dtm_sha256': digest, 'holdout_register_sha256': register_digest,
              'raster_separation_m': separation, 'covered_positive_count': len(positives),
              'control_coverage': positives, 'shortlist_limit': 12, 'gate_passed': None}
    metadata = {}
    for key, folder in (('baseline', args.baseline), ('bank_first', args.bank_first)):
        rows, meta = load_ranks(folder, digest)
        if meta['detector_sha256'] != frozen[f'{key}_sha256']:
            raise ValueError(f'{key} detector differs from its frozen version.')
        result[key] = report_variant(rows, meta, register, positives, result['shortlist_limit'])
        metadata[key] = meta
    if metadata['bank_first']['coarse_detector_sha256'] != frozen['baseline_sha256']:
        raise ValueError('Bank-first proposals must come from the frozen baseline code.')
    if metadata['baseline']['proposal_count'] != metadata['bank_first']['proposal_count']:
        raise ValueError('The two versions must process the same coarse proposal stream.')
    if metadata['baseline']['valid_pixels'] != metadata['bank_first']['valid_pixels']:
        raise ValueError('The two versions reported different valid raster coverage.')
    result['valid_terrain_km2'] = metadata['baseline']['valid_pixels'] / 1_000_000
    if args.review:
        apply_review(result, args.review, min(12, result['bank_first']['retained']), register)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'{len(positives)} covered published controls. Baseline and bank-first top-12 proximity counts: '
          f"{result['baseline']['controls_in_first_12']} and {result['bank_first']['controls_in_first_12']}.")
    if args.review:
        print(f"Visual gate {'passed' if result['gate_passed'] else 'fell short'}.")


if __name__ == '__main__':
    main()
