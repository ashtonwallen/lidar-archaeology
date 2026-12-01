"""Replay coarse proposals from the frozen ringfort run for a private rejection audit."""

import argparse
from collections import Counter
import csv
from functools import lru_cache
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rasterio
from rasterio.windows import Window

import detect as frozen


ACCEPTED_BUFFER_M = 50
REJECT_SEPARATION_M = 60
CONTROL_RADIUS_M = 45
PROFILE_FIELDS = ('failure_stage', 'failure_checks', 'valid_sectors', 'paired_sectors',
                  'gap_sectors', 'bank_m', 'ditch_m')
FIELDS = ('rank', 'easting', 'northing', 'row', 'column', 'radius_m', 'ditch_radius_m',
          'score', 'proposal_score', *PROFILE_FIELDS)


def windows(dtm):
    for y in range(0, dtm.height, frozen.TILE):
        for x in range(0, dtm.width, frozen.TILE):
            top, left = max(0, y - frozen.HALO), max(0, x - frozen.HALO)
            bottom = min(dtm.height, y + frozen.TILE + frozen.HALO)
            right = min(dtm.width, x + frozen.TILE + frozen.HALO)
            core = (y - top, min(y + frozen.TILE, dtm.height) - top,
                    x - left, min(x + frozen.TILE, dtm.width) - left)
            yield (left, top, right - left, bottom - top), core


def audit_fine_stage(relief, core, proposal):
    fitted = []
    choose_fit = frozen.choose_fit

    def record_fit(*args):
        result = choose_fit(*args)
        fitted.append(result)
        return result

    with patch.object(frozen, 'choose_fit', record_fit):
        refined = frozen.refine(relief, proposal)

    if refined is not None:
        row, column = refined['row'], refined['column']
        top, bottom, left, right = core
        margin = int(np.ceil(refined['ditch_radius_m'] + 10))
        stage = 'passed native checks'
        if not (top <= row < bottom and left <= column < right
                and margin <= row < relief.shape[0] - margin and margin <= column < relief.shape[1] - margin):
            stage = 'refined feature crossed core or raster margin'
        return dict(failure_stage=stage, valid_sectors=round(refined['valid_fraction'] * frozen.SECTORS),
                    paired_sectors=round(refined['pair_completeness'] * frozen.SECTORS),
                    gap_sectors=round(refined['gap_fraction'] * frozen.SECTORS),
                    bank_m=refined['bank_m'], ditch_m=refined['ditch_m'])

    if len(fitted) == 1 and fitted[0] is None:
        return dict(failure_stage='no valid native center fit')

    profile = fitted[-1] if fitted[-1] is not None else fitted[0]
    _, banks, ditches, pair = profile
    present = pair >= frozen.MIN_PAIR_HEIGHT_M
    valid = int(np.isfinite(pair).sum())
    paired = int(present.sum())
    gap = frozen.longest_gap(present)
    bank = float(np.nanmedian(banks))
    ditch = float(np.nanmedian(ditches))
    checks = [('paired sectors', paired < frozen.MIN_PAIR_SECTORS),
              ('consecutive gaps', gap > frozen.MAX_GAP_SECTORS),
              ('bank relief', bank < frozen.MIN_BANK_M),
              ('ditch relief', ditch < frozen.MIN_DITCH_M)]
    stage = 'frozen native geometry thresholds'
    if len(fitted) == 1:
        stage = 'initial paired-sector precheck'
    elif fitted[-1] is None:
        stage = 'no valid native radius fit'
    return dict(failure_stage=stage, failure_checks=' / '.join(name for name, failed in checks if failed),
                valid_sectors=valid, paired_sectors=paired, gap_sectors=gap, bank_m=bank, ditch_m=ditch)


def describe(dtm, item, check):
    row, column, radius, separation, strength, window, core, local = item
    easting, northing = dtm.transform * (column + 0.5, row + 0.5)
    return dict(easting=easting, northing=northing, row=row, column=column, radius_m=radius,
                ditch_radius_m=radius + separation, score=strength, proposal_score=strength,
                **check(window, core, local))


def audit_controls(dtm, proposals, sites, check):
    # The control locations enter only this separate post-ranking diagnosis.
    results = []
    for site in sites:
        x, y = float(site['easting']), float(site['northing'])
        row, col = dtm.index(x, y)
        region = dtm.read(1, window=Window(col - 55, row - 55, 111, 111), boundless=True,
                          masked=True, out_dtype='float32').filled(np.nan)
        eligible = []
        for item in proposals:
            rr, cc, radius, *_ = item
            east, north = dtm.transform * (cc + 0.5, rr + 0.5)
            distance = float(np.hypot(x - east, y - north))
            if distance <= CONTROL_RADIUS_M:
                eligible.append((distance, item, distance <= min(20, 0.70 * radius + 3)))
        near = [row for row in eligible if row[2]]

        def summarize(value):
            distance, item, within = value
            row = describe(dtm, item, check)
            details = {key: row[key] for key in ('radius_m', 'proposal_score', *PROFILE_FIELDS) if key in row}
            return dict(distance_m=round(distance, 2), inside_match_tolerance=within, **details)

        first = (near or eligible)[:1]
        nearest = sorted(eligible, key=lambda entry: entry[0])[:1]
        results.append(dict(id=site['id'], pilot_positive=bool(site.get('pilot_positive')),
                            finite_window_fraction=float(np.isfinite(region).mean()),
                            coarse_peaks_within_45_m=len(eligible), peaks_in_match_tolerance=len(near),
                            strongest=summarize(first[0]) if first else None,
                            nearest=summarize(nearest[0]) if nearest else None,
                            stages_in_match_tolerance=dict(Counter(summarize(value)['failure_stage'] for value in near))))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dtm', type=Path, default=frozen.ROOT / 'inputs/dtm.tif')
    parser.add_argument('--ranked', type=Path, default=frozen.ROOT / 'out/ranked.csv')
    parser.add_argument('--metadata', type=Path, default=frozen.ROOT / 'out/detector_metadata.json')
    parser.add_argument('--output', type=Path, default=frozen.ROOT / 'out/audit')
    parser.add_argument('--limit', type=int, default=8)
    parser.add_argument('--register', type=Path, help='Optional register for a separate post-ranking diagnosis.')
    parser.add_argument('--site', action='append', default=[], help='Additional register ID to diagnose.')
    args = parser.parse_args()
    metadata = json.loads(args.metadata.read_text(encoding='utf-8-sig'))
    for path, key in ((args.dtm, 'dtm_sha256'), (args.ranked, 'ranked_sha256'),
                      (Path(frozen.__file__), 'detector_sha256')):
        if frozen.sha256(path) != metadata[key]:
            raise ValueError(f'Audited {key} does not match the completed detector run.')
    with args.ranked.open(encoding='utf-8', newline='') as handle:
        accepted = [(int(row['row']), int(row['column'])) for row in csv.DictReader(handle)]
    selected = []
    with rasterio.open(args.dtm) as dtm:
        frozen.validate_raster(dtm, None)

        @lru_cache(maxsize=3)
        def window_relief(window):
            elevation = frozen.read_elevation(dtm, Window(*window))
            return frozen.relief_image(elevation) if np.isfinite(elevation).any() else None

        def check(window, core, local):
            return audit_fine_stage(window_relief(window), core, local)

        proposals = []
        for window, core in windows(dtm):
            relief = window_relief(window)
            if relief is None:
                continue
            local, _ = frozen.coarse_proposals(relief, core, 2)
            left, top, *_ = window
            proposals.extend((row + top, col + left, radius, sep, strength, window, core, proposal)
                             for proposal in local for row, col, radius, sep, strength in [proposal])
        if len(proposals) != metadata['proposal_count']:
            raise ValueError('Replayed coarse proposal count did not match the frozen run.')
        proposals.sort(key=lambda item: (-item[4], *item[:4]))
        for item in proposals:
            row, column, *_ = item
            if any(np.hypot(row - r, column - c) < ACCEPTED_BUFFER_M for r, c in accepted):
                continue
            if any(np.hypot(row - existing['row'], column - existing['column']) < REJECT_SEPARATION_M
                   for existing in selected):
                continue
            report = describe(dtm, item, check)
            if report['failure_stage'] == 'passed native checks':
                raise ValueError('A coarse proposal outside the accepted buffer passed frozen native checks.')
            selected.append(dict(rank=len(selected) + 1, **report))
            if len(selected) == args.limit:
                break

        args.output.mkdir(parents=True, exist_ok=True)
        table = args.output / 'rejected.csv'
        with table.open('w', encoding='utf-8', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(selected)
        report = dict(detector_sha256=metadata['detector_sha256'], dtm_sha256=metadata['dtm_sha256'],
                      frozen_ranked_sha256=metadata['ranked_sha256'], proposal_count=len(proposals),
                      rejected_sha256=frozen.sha256(table), accepted_exclusion_m=ACCEPTED_BUFFER_M,
                      rejected_separation_m=REJECT_SEPARATION_M, audited_rejects=len(selected),
                      failure_stages=dict(Counter(row['failure_stage'] for row in selected)))
        if args.register:
            register = json.loads(args.register.read_text(encoding='utf-8-sig'))
            sites = [site for site in register if site.get('pilot_positive') or site['id'] in args.site]
            report['post_ranking_controls'] = audit_controls(dtm, proposals, sites, check)
        (args.output / 'audit_metadata.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'Replayed {len(proposals):,} frozen proposals. Wrote {len(selected)} distinct fine-stage rejects.')


if __name__ == '__main__':
    main()
