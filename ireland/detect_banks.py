"""Rank circular and moderately oval banks using the original coarse proposal stream."""

import argparse
import csv
from functools import lru_cache
import json
from pathlib import Path
import time

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.spatial import cKDTree

from audit_proposals import windows
import detect as original


ROOT = Path(__file__).resolve().parent
VERSION = 'bank-first-2'
SECTORS = original.SECTORS
RADIAL = original.RADIAL
SECTOR_RADIAL = RADIAL.reshape(SECTORS, -1, 2).mean(axis=1)
SECTOR_RADIAL /= np.linalg.norm(SECTOR_RADIAL, axis=1, keepdims=True)
RADIUS_SHIFTS = (-7, -4, -2, 0, 2, 4, 7)
CENTER_SHIFTS = ((0, 0), (-4, 0), (4, 0), (0, -4), (0, 4), (-3, -3), (-3, 3), (3, -3), (3, 3),
                 (-8, 0), (8, 0), (0, -8), (0, 8), (-6, -6), (-6, 6), (6, -6), (6, 6),
                 (-8, -4), (-8, 4), (8, -4), (8, 4), (-4, -8), (-4, 8), (4, -8), (4, 8))
OVAL_AMPLITUDES = (0.115, 0.175)
OVAL_AXES = (0, 30, 60, 90, 120, 150)
MIN_BANK_SECTOR_M = 0.055
MIN_BANK_SECTORS = 9
MIN_OPPOSITE_PAIRS = 3
MAX_BANK_GAP = 6
MAX_BANK_RADIUS = 42
FIELDS = (*original.OUTPUT_FIELDS, 'shape', 'semi_major_m', 'semi_minor_m', 'axis_bearing_deg',
          'bank_completeness', 'scarp_fraction', 'median_supported_bank_m')


def ellipse_basis(angle):
    theta = np.deg2rad(angle)
    major = np.array([np.sin(theta), np.cos(theta)])
    return np.stack((major, np.array([major[1], -major[0]])), axis=1)


def radial_intersections(center, major, minor, angle):
    basis = ellipse_basis(angle) / (major, minor)
    rays = SECTOR_RADIAL @ basis
    offset = np.asarray(center) @ basis
    square = np.sum(rays ** 2, axis=1)
    dot = rays @ offset
    return (dot + np.sqrt(dot ** 2 + square * (1 - offset @ offset))) / square


@lru_cache(maxsize=None)
def templates(radius):
    configurations = []
    paths = []
    adjustment = []
    aspects = [(0, 0)] + [(amp, direction) for amp in OVAL_AMPLITUDES for direction in OVAL_AXES]
    for delta in RADIUS_SHIFTS:
        nominal = radius + delta
        if not min(original.RADII) <= nominal <= MAX_BANK_RADIUS:
            continue
        for center in CENTER_SHIFTS:
            for amplitude, direction in aspects:
                major = nominal * (1 + amplitude)
                minor = nominal * (1 - amplitude)
                if np.hypot(*center) >= 0.82 * minor:
                    continue
                path = radial_intersections(center, major, minor, direction)
                configurations.append((center, major, minor, direction))
                paths.append(path)
                adjustment.append(0.0018 * np.hypot(*center) + 0.060 * amplitude + 0.0010 * abs(delta))
    # A wider radial profile covers the ellipse extrema and cross-section flanks.
    rays = np.rint(paths).astype(int)
    start = int(rays.min())
    stop = int(rays.max())
    return configurations, np.asarray(adjustment), rays - start, start, stop


def angular_profiles(relief, row, column, start, stop):
    distances = np.arange(start - 3, stop + 12)
    points = np.array([row, column]) + distances[:, None, None] * RADIAL
    raw = original.sample(relief, points).reshape(len(distances), SECTORS, -1)
    counts = np.isfinite(raw).sum(axis=2)
    values = np.divide(np.nansum(raw, axis=2), counts, out=np.full(counts.shape, np.nan), where=counts >= 6)
    extent = stop - start + 1
    inside, crest, outside = (values[shift:shift + extent] for shift in (0, 3, 6))
    in_difference = crest - inside
    out_difference = crest - outside
    ridge = np.minimum(in_difference, out_difference)
    scarp = 0.64 * out_difference + 0.12 * np.minimum(in_difference, 0)
    bank = np.maximum(ridge, scarp)
    ditch_response = []
    for offset in original.SEPARATIONS:
        valley = values[3 + offset:3 + offset + extent]
        toe = values[6 + offset:6 + offset + extent]
        ditch_response.append(np.minimum(toe - valley, 0.7 * (crest - valley)))
    return bank, ridge, np.stack(ditch_response)


def fit_bank(relief, proposal, noise):
    row, column, radius, _, coarse_score = proposal
    geometries, adjustment, paths, start, stop = templates(radius)
    bank, ridge, ditch = angular_profiles(relief, row, column, start, stop)
    if np.count_nonzero(np.any(bank >= MIN_BANK_SECTOR_M, axis=0)) < MIN_BANK_SECTORS:
        return None
    sector = np.arange(SECTORS)
    response = bank[paths, sector]
    valid = np.isfinite(response)
    supported = response >= MIN_BANK_SECTOR_M
    count = supported.sum(axis=1)
    quarters = supported.reshape(len(paths), 4, -1).sum(axis=2).min(axis=1)
    halves = (supported[:, :8] & supported[:, 8:]).sum(axis=1)
    plausible = (count >= MIN_BANK_SECTORS) & (quarters >= 1) & (halves >= MIN_OPPOSITE_PAIRS)
    plausible &= valid.sum(axis=1) >= original.MIN_VALID_SECTORS
    indices = np.flatnonzero(plausible)
    if not len(indices):
        return None
    continuity = np.array([original.longest_gap(value) for value in supported[indices]])
    indices = indices[continuity <= MAX_BANK_GAP]
    continuity = continuity[continuity <= MAX_BANK_GAP]
    if not len(indices):
        return None

    amplitude = np.nansum(np.clip(response[indices], -0.12, 0.52), axis=1) / SECTORS
    coverage = count[indices] / SECTORS
    raw_bank = amplitude * coverage * (1 - continuity / SECTORS)
    ditch_response = ditch[:, paths[indices], sector]
    both = (ditch_response >= original.MIN_PAIR_HEIGHT_M) & supported[indices]
    paired_count = both.sum(axis=2)
    best_ditch = np.argmax(paired_count, axis=0)
    pairs = paired_count[best_ditch, np.arange(len(indices))] / SECTORS
    quality = raw_bank * (1 + 0.38 * pairs) - adjustment[indices]
    best = int(np.argmax(quality))
    index = indices[best]
    if raw_bank[best] < 0.027:
        return None
    center, major, minor, direction = geometries[index]
    row += center[0]
    column += center[1]
    nominal = np.sqrt(major * minor)
    chosen_ditch = best_ditch[best]
    ditch_values = ditch_response[chosen_ditch, best]
    ridge_values = ridge[paths[index], sector]
    bank_values = response[index]
    scarp = supported[index] & (ridge_values < MIN_BANK_SECTOR_M)
    score = float(max(0, quality[best]) / max(noise, 0.040) * np.sqrt(nominal / 18))
    ditch_height = float(np.nanmedian(ditch_values)) if np.isfinite(ditch_values).any() else None
    return dict(row=row, column=column, radius_m=float(nominal),
                ditch_radius_m=float(nominal + original.SEPARATIONS[chosen_ditch]),
                bank_m=float(np.nanmedian(bank_values)), ditch_m=ditch_height,
                pair_completeness=float(pairs[best]), gap_fraction=float(continuity[best] / SECTORS),
                valid_fraction=float(valid[index].mean()), proposal_score=coarse_score, terrain_noise_m=noise,
                shape='circle' if major == minor else 'ellipse', semi_major_m=major, semi_minor_m=minor,
                axis_bearing_deg=(direction + 90) % 180 if major != minor else None,
                bank_completeness=float(coverage[best]), scarp_fraction=float(scarp.sum() / count[index]),
                median_supported_bank_m=float(np.nanmedian(bank_values[supported[index]])), score=score)


def diagnostics(hit, elevation, relief, surface):
    # Reuse the v1 pond, drainage and surface checks on the equivalent-radius circle.
    probe = dict(hit)
    original.morphology(probe, elevation, relief, surface)
    fields = ('interior_relief_m', 'interior_flat_fraction', 'linear_continuations',
              'stream_flag', 'pond_flag', 'surface_height_fraction', 'modern_flag')
    hit.update((name, probe[name]) for name in fields)
    if hit['pond_flag']:
        hit['score'] *= 0.25
    if hit['stream_flag']:
        hit['score'] *= 0.60
    hit['score'] *= 0.80 ** min(hit['linear_continuations'], 4)


def scan_tile(elevation, core, surface, threads):
    relief = original.relief_image(elevation)
    proposals, texture = original.coarse_proposals(relief, core, threads)
    top, bottom, left, right = core
    hits = []
    for proposal in proposals:
        row, column, *_ = proposal
        noise = float(texture[row // 2, column // 2])
        hit = fit_bank(relief, proposal, noise)
        if hit is None:
            continue
        row, column = hit['row'], hit['column']
        margin = int(np.ceil(max(hit['semi_major_m'], hit['ditch_radius_m']) + 10))
        if not (top <= row < bottom and left <= column < right
                and margin <= row < elevation.shape[0] - margin and margin <= column < elevation.shape[1] - margin):
            continue
        diagnostics(hit, elevation, relief, surface)
        hits.append(hit)
    return hits, len(proposals)


def scan_raster(dtm, dsm, threads):
    original.validate_raster(dtm, dsm)
    detections = []
    proposal_count = 0
    valid_pixels = 0
    for window, core in windows(dtm):
        left, top, *_ = window
        elevation = original.read_elevation(dtm, Window(*window))
        core_area = elevation[core[0]:core[1], core[2]:core[3]]
        count = int(np.isfinite(core_area).sum())
        valid_pixels += count
        if not count:
            continue
        surface = original.read_elevation(dsm, Window(*window)) if dsm is not None else None
        local, proposals = scan_tile(elevation, core, surface, threads)
        proposal_count += proposals
        for hit in local:
            hit['row'] += top
            hit['column'] += left
            detections.append(hit)
    filtered = deduplicate(detections)
    for rank, hit in enumerate(filtered, 1):
        easting, northing = dtm.transform * (hit['column'] + 0.5, hit['row'] + 0.5)
        hit.update(rank=rank, easting=easting, northing=northing)
    return filtered, proposal_count, len(detections), valid_pixels


def deduplicate(detections):
    ordered = sorted(detections, key=lambda hit: (-hit['score'], hit['row'], hit['column'],
                                                   hit['radius_m'], hit['ditch_radius_m']))
    if not ordered:
        return []
    centers = np.array([(item['row'], item['column']) for item in ordered])
    radii = np.array([item['radius_m'] for item in ordered])
    tree = cKDTree(centers)
    kept = np.zeros(len(ordered), dtype=bool)
    for index, center in enumerate(centers):
        nearby = np.asarray(tree.query_ball_point(center, MAX_BANK_RADIUS * original.NMS_DISTANCE_FACTOR))
        nearby = nearby[kept[nearby]]
        separation = np.linalg.norm(centers[nearby] - center, axis=1)
        threshold = np.maximum(radii[nearby], radii[index]) * original.NMS_DISTANCE_FACTOR
        kept[index] = not np.any(separation < threshold)
    return [hit for index, hit in enumerate(ordered) if kept[index]]


def synthetic_check():
    rng = np.random.default_rng(1027)
    yy, xx = np.indices((400, 440))
    z = 70 + 0.033 * yy - 0.017 * xx + rng.normal(0, 0.021, yy.shape)
    examples = ((94, 115, 19, 19), (236, 119, 36, 26))
    for index, (row, column, major, minor) in enumerate(examples):
        relative = np.stack((yy - row, xx - column), axis=-1)
        local = relative @ ellipse_basis(60 if index else 0) / (major, minor)
        edge = (np.linalg.norm(local, axis=-1) - 1) * min(major, minor)
        if index:
            interrupted = ~((relative[..., 0] > 0) & (np.abs(relative[..., 1]) < 0.44 * relative[..., 0]))
            z += interrupted * 0.24 / (1 + np.exp(np.clip(edge * 1.45, -50, 50)))
            z += interrupted * 0.10 * np.exp(-0.5 * (edge / 1.25) ** 2)
        else:
            z += 0.35 * np.exp(-0.5 * (edge / 1.2) ** 2) - 0.22 * np.exp(-0.5 * ((edge - 4) / 1.0) ** 2)
    pond = np.hypot(yy - 110, xx - 316)
    z -= 1.15 / (1 + np.exp(np.clip((pond - 20), -50, 50)))
    z += 0.50 * np.exp(-0.5 * ((yy - 315 + (xx - 250) * 0.26) / 1.3) ** 2)
    z += 0.18 * np.exp(-0.5 * ((xx - 278) / 1.2) ** 2) * (np.abs(yy - 237) < 21)
    z[25:45, 168:201] = np.nan
    hits, proposals = scan_tile(z.astype('float32'), (0, z.shape[0], 0, z.shape[1]), None, 2)
    ranked = deduplicate(hits)
    for row, column, major, minor in examples:
        expected = np.sqrt(major * minor)
        assert any(np.hypot(hit['row'] - row, hit['column'] - column) <= 6
                   and abs(hit['radius_m'] - expected) <= 5 for hit in ranked[:12]), 'Missed simulated bank.'
    assert not any(np.hypot(hit['row'] - 110, hit['column'] - 316) <= 7
                   and hit['score'] > 0.5 for hit in ranked), 'Pond survived as a strong ring.'
    assert not any(abs(hit['row'] - 315 + (hit['column'] - 250) * 0.26) < 5
                   and hit['score'] > 0.5 for hit in ranked), 'Ridge survived as a strong ring.'
    print(f'Synthetic checks passed: two planted banks in {len(ranked)} ranks from {proposals} proposals.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dtm', type=Path, default=ROOT / 'inputs/dtm.tif')
    parser.add_argument('--dsm', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT / 'out/bank_calibration')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--synthetic', action='store_true')
    args = parser.parse_args()
    if args.synthetic:
        synthetic_check()
        return
    if args.threads < 1:
        parser.error('--threads must be at least 1.')
    start = time.perf_counter()
    default_dsm = args.dtm.with_name('dsm.tif')
    dsm_path = args.dsm if args.dsm is not None else default_dsm if default_dsm.is_file() else None
    with rasterio.open(args.dtm) as dtm:
        if dsm_path is not None:
            with rasterio.open(dsm_path) as dsm:
                ranked, proposals, matches, valid = scan_raster(dtm, dsm, args.threads)
        else:
            ranked, proposals, matches, valid = scan_raster(dtm, None, args.threads)
        width, height = dtm.width, dtm.height
    args.output.mkdir(parents=True, exist_ok=True)
    table = args.output / 'ranked.csv'
    temp = table.with_suffix('.tmp.csv')
    with temp.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for hit in ranked:
            writer.writerow({key: round(value, 5) if isinstance(value, (float, np.floating)) else value
                             for key, value in hit.items()})
    temp.replace(table)
    metadata = dict(version=VERSION, dtm_sha256=original.sha256(args.dtm),
                    dsm_sha256=original.sha256(dsm_path) if dsm_path else None,
                    detector_sha256=original.sha256(Path(__file__)),
                    coarse_detector_sha256=original.sha256(Path(original.__file__)),
                    ranked_sha256=original.sha256(table), epsg=2157, pixel_size_m=1, width=width, height=height,
                    valid_pixels=valid, proposal_count=proposals, pre_dedup_count=matches, retained=len(ranked),
                    seconds=round(time.perf_counter() - start, 2), center_shifts_m=CENTER_SHIFTS,
                    radius_shifts_m=RADIUS_SHIFTS, oval_amplitudes=OVAL_AMPLITUDES, oval_axes_deg=OVAL_AXES,
                    minimum_bank_sector_m=MIN_BANK_SECTOR_M, minimum_bank_sectors=MIN_BANK_SECTORS,
                    maximum_bank_gap_sectors=MAX_BANK_GAP, minimum_opposite_pairs=MIN_OPPOSITE_PAIRS,
                    maximum_nominal_bank_radius_m=MAX_BANK_RADIUS, registry_used=False)
    meta = args.output / 'detector_metadata.json'
    temp = meta.with_suffix('.tmp.json')
    temp.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    temp.replace(meta)
    print(f'{valid / 1e6:.2f} square km of valid DTM, {proposals:,} proposals, {len(ranked):,} bank ranks.')


if __name__ == '__main__':
    main()
