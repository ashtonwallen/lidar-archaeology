"""Blind bank-and-outer-ditch ring detector for a 1 m Irish DTM."""

import argparse
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import rasterio
from rasterio.windows import Window
from scipy.fft import irfft2, rfft2
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter, sobel


ROOT = Path(__file__).resolve().parent
VERSION = 'ringfort-pilot-1'
RADII = (10, 12, 14, 16, 18, 20, 22, 24, 26, 29, 32, 35, 36)
SEPARATIONS = (3, 5, 7)
TILE = 1000
HALO = 96
SECTORS = 16
SAMPLES_PER_SECTOR = 8
MIN_PAIR_HEIGHT_M = 0.055
MIN_PROPOSAL = 0.72
MIN_PAIR_SECTORS = 10
MAX_GAP_SECTORS = 4
MIN_VALID_SECTORS = 13
MIN_BANK_M = 0.09
MIN_DITCH_M = 0.065
NMS_DISTANCE_FACTOR = 0.58
ANGLE = 2 * np.pi * (np.arange(SECTORS * SAMPLES_PER_SECTOR) + 0.5) / (SECTORS * SAMPLES_PER_SECTOR)
RADIAL = np.stack((np.sin(ANGLE), np.cos(ANGLE)), axis=-1)
OUTPUT_FIELDS = ('rank', 'easting', 'northing', 'row', 'column', 'radius_m', 'ditch_radius_m',
                 'score', 'bank_m', 'ditch_m', 'pair_completeness', 'gap_fraction',
                 'valid_fraction', 'terrain_noise_m', 'proposal_score', 'interior_relief_m',
                 'interior_flat_fraction', 'linear_continuations', 'stream_flag', 'pond_flag',
                 'surface_height_fraction', 'modern_flag')


def relief_image(z):
    valid = np.isfinite(z)
    if valid.all():
        narrow = gaussian_filter(z, 0.60)
        broad = gaussian_filter(z, 7.0)
    else:
        values = np.where(valid, z, 0)
        weights = valid.astype('float32')
        narrow = gaussian_filter(values, 0.60) / np.maximum(gaussian_filter(weights, 0.60), 1e-4)
        broad = gaussian_filter(values, 7.0) / np.maximum(gaussian_filter(weights, 7.0), 1e-4)
    return np.where(valid, narrow - broad, np.nan)


@lru_cache(maxsize=4)
def ring_transforms(shape):
    # Native 2 m area averaging is followed by a roughly 3 m wide smooth ring.
    # Keep cyclic kernels to reuse one transform. The edge guard prevents wrapping.
    radius_limit = max(RADII) + max(SEPARATIONS) + 4
    coords = np.arange(-radius_limit // 2, radius_limit // 2 + 1)
    distance = 2 * np.hypot(coords[:, None], coords[None, :])
    key = np.ix_(coords % shape[0], coords % shape[1])
    radii = set(RADII) | {radius + offset for radius in RADII for offset in SEPARATIONS}
    kernels = {}
    for radius in sorted(radii):
        ring = np.exp(-0.5 * ((distance - radius) / 1.35) ** 2)
        ring[np.abs(distance - radius) > 4.1] = 0
        kernel = np.zeros(shape, dtype='float32')
        kernel[key] = ring / ring.sum()
        kernels[radius] = rfft2(kernel).conj()
    return kernels


def coarse_proposals(relief, core, threads):
    height, width = relief.shape
    h, w = height // 2, width // 2
    if min(h, w) < 49:
        return [], None
    raw = relief[:2 * h, :2 * w].reshape(h, 2, w, 2)
    block = np.where(np.isfinite(raw), raw, 0).mean(axis=(1, 3))
    valid = np.isfinite(raw).mean(axis=(1, 3))
    valid = gaussian_filter(valid.astype('float32'), 6) >= 0.82
    noise = np.maximum(np.sqrt(gaussian_filter(np.clip(block, -0.35, 0.35) ** 2, 12)), 0.023)
    fourier = rfft2(np.clip(block, -1.75, 1.75), workers=threads)
    kernels = ring_transforms(block.shape)
    best = np.full(block.shape, -np.inf, dtype='float32')
    bank_choice = np.zeros(block.shape, dtype='uint8')
    ditch_choice = np.zeros(block.shape, dtype='uint8')
    rows, columns = np.indices(block.shape, sparse=True)
    border = np.minimum(np.minimum(rows, h - 1 - rows), np.minimum(columns, w - 1 - columns))
    top, bottom, left, right = core
    core_mask = ((2 * rows + 1 >= top) & (2 * rows + 1 < bottom)
                 & (2 * columns + 1 >= left) & (2 * columns + 1 < right))
    for radius in RADII:
        eligible = (border >= (radius + max(SEPARATIONS) + 10) / 2) & valid & core_mask
        if not eligible.any():
            continue
        for offset in SEPARATIONS:
            kernel = kernels[radius] - kernels[radius + offset]
            response = irfft2(fourier * kernel, s=block.shape, workers=threads)
            strength = response * np.sqrt(radius / 18) / noise
            better = (strength > best) & eligible
            best[better] = strength[better]
            bank_choice[better] = radius
            ditch_choice[better] = offset
    peaks = np.argwhere((best >= MIN_PROPOSAL) & (best == maximum_filter(best, size=7)))
    proposals = [(int(2 * r + 1), int(2 * c + 1), int(bank_choice[r, c]),
                  int(ditch_choice[r, c]), float(best[r, c])) for r, c in peaks]
    return proposals, noise


def sample(image, points):
    return map_coordinates(image, np.moveaxis(points, -1, 0), order=1, mode='constant', cval=np.nan)


def sector_profiles(relief, configurations):
    coordinates = np.asarray(configurations, dtype=float)
    bank_radius = coordinates[:, 2]
    ditch_radius = bank_radius + coordinates[:, 3]
    shells = np.stack((bank_radius - 2.6, bank_radius, ditch_radius, ditch_radius + 2.8), axis=1)
    locations = coordinates[:, None, None, :2] + shells[:, :, None, None] * RADIAL
    samples = sample(relief, locations).reshape(len(coordinates), 4, SECTORS, SAMPLES_PER_SECTOR)
    counts = np.isfinite(samples).sum(axis=-1)
    means = np.divide(np.nansum(samples, axis=-1), counts,
                      out=np.full(counts.shape, np.nan), where=counts >= 6)
    inside, crest, trough, outside = means.transpose(1, 0, 2)
    swing = (crest - trough) * 0.7
    bank = np.minimum(crest - inside, swing)
    ditch = np.minimum(outside - trough, swing)
    pair = np.minimum(bank, ditch)
    return bank, ditch, pair


def choose_fit(relief, configurations):
    banks, ditches, pairs = sector_profiles(relief, configurations)
    valid = np.isfinite(pairs).sum(axis=1)
    valid_rows = np.flatnonzero(valid >= MIN_VALID_SECTORS)
    if not len(valid_rows):
        return None
    profiles = np.clip(pairs[valid_rows], -0.40, 0.85)
    covered = (profiles >= MIN_PAIR_HEIGHT_M).mean(axis=1)
    quality = np.nanmedian(profiles, axis=1) + 0.14 * covered + 0.45 * np.nanpercentile(profiles, 25, axis=1)
    best = valid_rows[int(np.argmax(quality))]
    return configurations[best], banks[best], ditches[best], pairs[best]


def longest_gap(present):
    good = np.flatnonzero(present)
    if len(good) == 0:
        return len(present)
    return int(np.max(np.diff(np.r_[good, good[0] + len(present)])) - 1)


def refine(relief, proposal):
    row, column, radius, offset, proposal_score = proposal
    trial_centers = [(row + dy, column + dx, radius, offset)
                     for dy in (0, -1, 1, -2, 2) for dx in (0, -1, 1, -2, 2)
                     if abs(dy) + abs(dx) <= 2]
    fit = choose_fit(relief, trial_centers)
    if fit is None or np.count_nonzero(fit[3] >= MIN_PAIR_HEIGHT_M) < 7:
        return None
    (row, column, radius, offset), _, _, _ = fit
    trial_radii = [(row, column, radius + dr, offset + ds)
                   for dr in (0, -0.75, 0.75, -1.5, 1.5) for ds in (0, -1, 1)
                   if min(RADII) <= radius + dr <= max(RADII) and 2.0 <= offset + ds <= 8.0]
    fit = choose_fit(relief, trial_radii)
    if fit is None:
        return None
    (_, _, radius, offset), banks, ditches, pair = fit
    present = pair >= MIN_PAIR_HEIGHT_M
    count = np.count_nonzero(present)
    gap = longest_gap(present)
    bank = float(np.nanmedian(banks))
    ditch = float(np.nanmedian(ditches))
    if count < MIN_PAIR_SECTORS or gap > MAX_GAP_SECTORS or bank < MIN_BANK_M or ditch < MIN_DITCH_M:
        return None
    return dict(row=row, column=column, radius_m=radius, ditch_radius_m=radius + offset,
                bank_m=bank, ditch_m=ditch, pair_completeness=count / SECTORS,
                gap_fraction=gap / SECTORS, valid_fraction=np.isfinite(pair).mean(),
                proposal_score=proposal_score)


def linear_continuations(relief, center, radius, bank):
    angles = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    radial = np.column_stack((np.sin(angles), np.cos(angles)))
    tangent = np.column_stack((-radial[:, 1], radial[:, 0]))
    start = max(12.0, np.sqrt(6 * radius))
    distance = start + 2.5 * np.arange(5)
    offsets = np.stack((-distance, distance))
    tracks = center + radius * radial[:, None, None, :] + offsets[None, :, :, None] * tangent[:, None, None, :]
    test = tracks[:, :, :, None, :] + np.array([0, -2.6, 2.6])[None, None, None, :, None] * radial[:, None, None, None, :]
    crest, left, right = sample(relief, test).transpose(3, 0, 1, 2)
    threshold = max(0.075, 0.6 * bank)
    coherent = (np.minimum(crest - left, crest - right) >= threshold).sum(axis=-1) >= 4
    return int(np.count_nonzero(coherent.all(axis=1)))


def morphology(candidate, z, relief, surface):
    row, column = candidate['row'], candidate['column']
    radius, outer = candidate['radius_m'], candidate['ditch_radius_m']
    center = np.array([row, column])
    extent = int(np.ceil(outer + 10))
    local = z[row - extent:row + extent + 1, column - extent:column + extent + 1]
    yy, xx = np.indices(local.shape) - extent
    distance = np.hypot(yy, xx)
    inside = distance <= 0.60 * radius
    outside = (distance >= outer + 5) & (distance <= outer + 9)
    good_outer = outside & np.isfinite(local)
    good_inner = inside & np.isfinite(local)
    level = float('nan')
    flat = float('nan')
    if np.count_nonzero(good_outer) >= 30 and np.count_nonzero(good_inner) >= 20:
        design = np.stack((np.ones_like(yy), yy, xx), axis=-1)
        plane = np.linalg.lstsq(design[good_outer], local[good_outer], rcond=None)[0]
        level = float(np.median(local[good_inner] - design[good_inner] @ plane))
        valid = np.isfinite(local)
        filtered = gaussian_filter(np.where(valid, local, 0), 1.0)
        smooth = filtered / np.maximum(gaussian_filter(valid.astype('float32'), 1.0), 1e-4)
        grade = np.hypot(sobel(smooth, axis=0), sobel(smooth, axis=1)) / 8
        flat = float(np.mean(grade[good_inner] < 0.009))
    pond = bool(level <= -0.20 and flat >= 0.60)

    # Two outward lows on opposite sides are a through-drain or stream cue.
    directions = RADIAL[::SAMPLES_PER_SECTOR]
    traces = center + (outer + np.arange(4, 13, 2))[None, :, None] * directions[:, None, :]
    flank = np.stack((-directions[:, 1], directions[:, 0]), axis=-1)
    a = sample(relief, traces)
    b = sample(relief, traces + flank[:, None, :] * 2.8)
    c = sample(relief, traces - flank[:, None, :] * 2.8)
    low = (np.minimum(b - a, c - a) >= 0.075).sum(axis=1) >= 3
    stream = bool(np.any(low & (np.roll(low, 7) | np.roll(low, 8) | np.roll(low, 9))))
    linear = linear_continuations(relief, center, radius, candidate['bank_m'])

    surface_fraction = None
    if surface is not None:
        cover = surface[row - extent:row + extent + 1, column - extent:column + extent + 1]
        values = (cover - local)[inside & np.isfinite(cover) & np.isfinite(local)]
        if len(values) >= 20:
            surface_fraction = float(np.mean(values > 1.8))
    # Above-ground cover is advisory because scrub/trees can also occupy true forts.
    modern = bool(linear >= 2 or (surface_fraction is not None and surface_fraction >= 0.50))
    candidate.update(interior_relief_m=level if np.isfinite(level) else None,
                     interior_flat_fraction=flat if np.isfinite(flat) else None,
                     linear_continuations=linear, stream_flag=stream, pond_flag=pond,
                     surface_height_fraction=surface_fraction, modern_flag=modern)


def scan_array(z, core, surface=None, threads=2):
    relief = relief_image(z)
    proposals, noise = coarse_proposals(relief, core, threads)
    matches = []
    top, bottom, left, right = core
    for proposal in proposals:
        candidate = refine(relief, proposal)
        if candidate is None:
            continue
        row, column = candidate['row'], candidate['column']
        extent = int(np.ceil(candidate['ditch_radius_m'] + 10))
        if not (top <= row < bottom and left <= column < right
                and extent <= row < z.shape[0] - extent and extent <= column < z.shape[1] - extent):
            continue
        local_noise = float(noise[row // 2, column // 2])
        strength = np.sqrt(candidate['bank_m'] * candidate['ditch_m']) / max(0.036, local_noise)
        score = strength * candidate['pair_completeness'] * (1 - candidate['gap_fraction'])
        score *= np.sqrt(candidate['radius_m'] / 18)
        morphology(candidate, z, relief, surface)
        score *= 0.35 if candidate['pond_flag'] else 1
        score *= 0.70 if candidate['stream_flag'] else 1
        score *= 0.88 ** min(candidate['linear_continuations'], 4)
        candidate.update(score=float(score), terrain_noise_m=local_noise)
        matches.append(candidate)
    return matches, len(proposals)


def deduplicate(matches):
    ordered = sorted(matches, key=lambda hit: (-hit['score'], hit['row'], hit['column'],
                                                hit['radius_m'], hit['ditch_radius_m']))
    cells = {}
    unique = []
    cell_size = int(np.ceil(max(RADII) * NMS_DISTANCE_FACTOR))
    for hit in ordered:
        row, column = hit['row'], hit['column']
        a, b = row // cell_size, column // cell_size
        nearby = [other for i in range(a - 1, a + 2) for j in range(b - 1, b + 2)
                  for other in cells.get((i, j), [])]
        if any(np.hypot(row - other['row'], column - other['column'])
               < NMS_DISTANCE_FACTOR * max(hit['radius_m'], other['radius_m']) for other in nearby):
            continue
        cells.setdefault((a, b), []).append(hit)
        unique.append(hit)
    return unique


def read_elevation(source, window):
    result = source.read(1, window=window, masked=True, out_dtype='float32').filled(np.nan)
    return np.where(np.isfinite(result), result, np.nan)


def validate_raster(dtm, dsm):
    grid = dtm.transform
    if dtm.crs is None or dtm.crs.to_epsg() != 2157:
        raise ValueError('DTM must use Irish Transverse Mercator (EPSG:2157).')
    if not np.allclose([grid.a, grid.e, grid.b, grid.d], [1, -1, 0, 0], rtol=0, atol=1e-7):
        raise ValueError('DTM must be a north-up, native 1 m grid.')
    if dsm is not None and (dtm.crs != dsm.crs or dtm.shape != dsm.shape
                            or not grid.almost_equals(dsm.transform, precision=1e-7)):
        raise ValueError('Optional DSM must match the DTM extent and native grid.')


def scan_raster(dtm, dsm, threads):
    validate_raster(dtm, dsm)
    matches = []
    proposal_total = 0
    valid_pixels = 0
    for y in range(0, dtm.height, TILE):
        for x in range(0, dtm.width, TILE):
            top, left = max(0, y - HALO), max(0, x - HALO)
            bottom = min(dtm.height, y + TILE + HALO)
            right = min(dtm.width, x + TILE + HALO)
            window = Window(left, top, right - left, bottom - top)
            core = (y - top, min(y + TILE, dtm.height) - top,
                    x - left, min(x + TILE, dtm.width) - left)
            z = read_elevation(dtm, window)
            core_area = z[core[0]:core[1], core[2]:core[3]]
            count = int(np.count_nonzero(np.isfinite(core_area)))
            valid_pixels += count
            if count == 0:
                continue
            surface = read_elevation(dsm, window) if dsm is not None else None
            detections, proposals = scan_array(z, core, surface, threads)
            proposal_total += proposals
            for hit in detections:
                hit['row'] += top
                hit['column'] += left
                matches.append(hit)
    ranked = deduplicate(matches)
    for rank, hit in enumerate(ranked, 1):
        easting, northing = dtm.transform * (hit['column'] + 0.5, hit['row'] + 0.5)
        hit.update(rank=rank, easting=easting, northing=northing)
    return ranked, proposal_total, len(matches), valid_pixels


def synthetic_check():
    rng = np.random.default_rng(721)
    yy, xx = np.indices((396, 420))
    z = 113 + yy * 0.038 - xx * 0.023 + gaussian_filter(rng.normal(0, 0.065, yy.shape), 0.8)
    forts = ((101, 97, 17, 4.5), (237, 113, 29, 6))
    for index, (row, column, radius, sep) in enumerate(forts):
        dy, dx = yy - row, xx - column
        distance = np.hypot(dy, dx)
        gap = (~((dx > 0) & (np.abs(dy) < 0.37 * dx))) if index else True
        z += gap * (0.32 * np.exp(-0.5 * ((distance - radius) / 1.25) ** 2)
                    - 0.23 * np.exp(-0.5 * ((distance - radius - sep) / 1.2) ** 2))
    depth = np.hypot(yy - 107, xx - 303)
    z -= 1.10 / (1 + np.exp((depth - 19) / 1.0))
    z += 0.42 * np.exp(-0.5 * ((yy - 303 + (xx - 250) * 0.26) / 1.3) ** 2)
    z += (np.abs(yy - 234) < 16) * 0.07 * np.exp(-0.5 * ((xx - 283) / 1.2) ** 2)
    z[30:50, 161:225] = np.nan
    found, proposals = scan_array(z.astype('float32'), (0, z.shape[0], 0, z.shape[1]))
    found = deduplicate(found)
    for row, column, radius, _ in forts:
        assert any(np.hypot(hit['row'] - row, hit['column'] - column) <= 3.5
                   and abs(hit['radius_m'] - radius) <= 2.0 for hit in found), 'Missed simulated bank–ditch pair.'
    assert not any(np.hypot(hit['row'] - 107, hit['column'] - 303) <= 6
                   and hit['score'] > 0.5 for hit in found), 'Simulated pond survived as a strong ring.'
    assert not any(abs(hit['row'] - 303 + (hit['column'] - 250) * 0.26) < 5
                   and hit['score'] > 0.5 for hit in found), 'Simulated linear ridge survived as a strong ring.'
    print(f'Synthetic validation passed. Two inserted forts recovered among {len(found)} ranks and {proposals} proposals.')


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dtm', type=Path, default=ROOT / 'inputs' / 'dtm.tif')
    parser.add_argument('--dsm', type=Path, help='Aligned 1 m surface raster. Defaults to inputs/dsm.tif when present.')
    parser.add_argument('--output', type=Path, default=ROOT / 'out')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--synthetic', action='store_true', help='Test simulated rings, pond and linear feature.')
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
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    table = out / 'ranked.csv'
    temp = table.with_suffix('.tmp.csv')
    with temp.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        for hit in ranked:
            row = {k: round(v, 5) if isinstance(v, (float, np.floating)) else v for k, v in hit.items()}
            writer.writerow(row)
    temp.replace(table)
    metadata = dict(version=VERSION, dtm_sha256=sha256(args.dtm), dsm_sha256=sha256(dsm_path) if dsm_path else None,
                    detector_sha256=sha256(Path(__file__)), ranked_sha256=sha256(table), epsg=2157,
                    pixel_size_m=1, width=width, height=height, valid_pixels=valid, proposal_count=proposals,
                    pre_dedup_count=matches, retained=len(ranked), seconds=round(time.perf_counter() - start, 2),
                    coarse_radii_m=RADII, coarse_bank_ditch_separations_m=SEPARATIONS,
                    min_proposal_strength=MIN_PROPOSAL, sectors=SECTORS, minimum_pair_sectors=MIN_PAIR_SECTORS,
                    maximum_consecutive_gap_sectors=MAX_GAP_SECTORS, minimum_valid_sectors=MIN_VALID_SECTORS,
                    minimum_sector_pair_height_m=MIN_PAIR_HEIGHT_M, minimum_bank_height_m=MIN_BANK_M,
                    minimum_ditch_depth_m=MIN_DITCH_M, nms_distance_factor=NMS_DISTANCE_FACTOR,
                    bank_scale_source='https://www.archaeology.ie/sites/default/files/media/publications/nms-farmers-journal-07.pdf',
                    registry_used=False)
    meta = out / 'detector_metadata.json'
    temp = meta.with_suffix('.tmp.json')
    temp.write_text(json.dumps(metadata, indent=2) + '\n', encoding='utf-8')
    temp.replace(meta)
    print(f'{valid / 1e6:.2f} km² of valid DTM, {proposals:,} proposals, {len(ranked):,} ranked rings.')


if __name__ == '__main__':
    main()
