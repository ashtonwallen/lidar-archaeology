"""Rank narrow geometric reflectance traces in recent forest-loss patches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from pyproj import Transformer
from scipy.fft import irfft2, rfft2
from scipy.ndimage import gaussian_filter, map_coordinates, maximum_filter
from scipy.spatial.distance import cdist

from composites import ROOT, grid_for


PIXEL_METRES = 10
MIN_CLEAR = 3
MIN_EXPOSED_TRACE = 0.70
SECTORS = 12
SAMPLES = 6
RADII = (50, 60, 70, 80, 95, 110, 130, 150, 175, 200)
FAMILIES = ('B8', 'NDVI', 'VIS')
TEXTURE_FLOORS = {'B8': 0.007, 'NDVI': 0.013, 'VIS': 0.004}
OUTPUT_FIELDS = ('rank', 'id', 'region', 'loss_year', 'year', 'longitude', 'latitude',
                 'row', 'column', 'shape', 'variant', 'radius_m', 'angle_deg', 'score',
                 'band', 'sign', 'completeness', 'gap', 'sector_strength', 'alt_band',
                 'repeat_year', 'patch_trace_fraction', 'patch_edge_fraction',
                 'open_trace_fraction', 'pond_fraction', 'linear_extensions')


@dataclass(frozen=True)
class Template:
    shape: str
    variant: str
    radius: float
    angle: float
    trace: np.ndarray
    normals: np.ndarray
    sides: tuple
    gap_line: np.ndarray | None


def interpolate_path(vertices, count):
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(vertices, axis=0), axis=1))]
    step = distances[-1] / count

    def xy(positions):
        return np.column_stack([np.interp(positions, distances, axis) for axis in vertices.T])

    positions = (np.arange(count) + 0.5) * step
    points = xy(positions)
    tangent = xy(positions + step / 4) - xy(positions - step / 4)
    normal = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    return points, normal


def template_for(shape, variant, radius, angle):
    theta = np.deg2rad(angle)
    rotate = radius / PIXEL_METRES * np.array([[np.cos(theta), np.sin(theta)],
                                              [-np.sin(theta), np.cos(theta)]])
    sides = ()
    gap = None
    if shape == 'circle':
        a = 2 * np.pi * (np.arange(SECTORS * SAMPLES) + 0.5) / (SECTORS * SAMPLES)
        trace = np.column_stack((np.cos(a), np.sin(a)))
        normals = trace.copy()
    else:
        vertices = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [-1, -1]], dtype=float)
        if shape == 'square':
            paths = [vertices[index:index + 2] for index in range(4)]
            sides = tuple(paths)
        elif variant == 'angular':
            paths = [vertices[index:index + 2] for index in range(3)]
            sides = tuple(paths)
            gap = vertices[3:5]
        else:
            a = np.linspace(-np.pi / 2, np.pi / 2, 21)
            bowl = np.column_stack((np.cos(a), np.sin(a)))
            paths = [np.array([[-1, -1], [0, -1]]), bowl, np.array([[0, 1], [-1, 1]])]
            sides = (paths[0], paths[2])
            gap = vertices[3:5]
        parts = [interpolate_path(path, SECTORS * SAMPLES // len(paths)) for path in paths]
        trace, normals = (np.concatenate(values) for values in zip(*parts))
    return Template(shape, variant, radius, angle, trace @ rotate,
                    normals @ (rotate * PIXEL_METRES / radius),
                    tuple(side @ rotate for side in sides), None if gap is None else gap @ rotate)


def rasterize_kernel(template, shape):
    """Draw fractional-pixel trace and flanks for circular FFT correlation."""
    offsets = np.array([0, -2, 2])[:, None, None]
    tracks = template.trace + offsets * template.normals
    weights = np.repeat([1, -0.5, -0.5], tracks.shape[1]) / tracks.shape[1]
    tracks = tracks.reshape(-1, 2)
    lower = np.floor(tracks).astype(int)
    fraction = tracks - lower
    grid = np.zeros(shape, dtype=np.float32)
    for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1)):
        vertical = fraction[:, 0] if dy else 1 - fraction[:, 0]
        horizontal = fraction[:, 1] if dx else 1 - fraction[:, 1]
        key = ((lower[:, 0] + dy) % shape[0], (lower[:, 1] + dx) % shape[1])
        np.add.at(grid, key, weights * vertical * horizontal)
    return rfft2(grid).conj()


@lru_cache(maxsize=4)
def template_bank(shape):
    return [(template, rasterize_kernel(template, shape))
            for kind, variant, angles in (('circle', 'round', (0,)),
                                          ('square', 'angular', range(0, 90, 15)),
                                          ('u', 'angular', range(0, 360, 30)),
                                          ('u', 'rounded', range(0, 360, 30)))
            for radius in RADII for angle in angles
            for template in [template_for(kind, variant, radius, angle)]]


def sample(image, points):
    coordinates = np.moveaxis(points, -1, 0)
    return map_coordinates(image, coordinates, order=1, mode='constant', cval=np.nan)


def season_fields(data, year):
    keys = [f'{band}_{year}' for band in ('N', 'B2', 'B3', 'B4', 'B8', 'NDVI')]
    if any(key not in data for key in keys):
        return None
    count, blue, green, red, nir, ndvi = (np.asarray(data[key], dtype=np.float32) for key in keys)
    valid = count >= MIN_CLEAR
    blue, green, red, nir, ndvi = [np.where(valid & (field > -1.01), field, np.nan)
                                  for field in (blue, green, red, nir, ndvi)]
    visible = (blue + green + red) / 3
    ndwi = (green - nir) / np.maximum(green + nir, 1e-5)
    water = np.isfinite(ndwi) & (ndwi > 0.04) & (nir < 0.19)
    return {'B8': nir, 'NDVI': ndvi, 'VIS': visible}, water


def transform_fields(images):
    fourier = []
    scales = []
    for band in FAMILIES:
        field = images[band]
        valid = np.isfinite(field)
        if not valid.any():
            return None
        # Centering eliminates the spectral level. Local smoothing fills temporary gaps
        # for the first pass, while trace verification uses the original clear pixels.
        centered = np.where(valid, field - np.median(field[valid]), 0)
        count = gaussian_filter(valid.astype(np.float32), 2)
        smooth = gaussian_filter(centered, 2) / np.maximum(count, 0.05)
        filled = np.where(valid, centered, smooth)
        texture = np.minimum(np.abs(filled - smooth), TEXTURE_FLOORS[band] * 6)
        scale = np.maximum(np.sqrt(gaussian_filter(texture ** 2, 8)), TEXTURE_FLOORS[band])
        fourier.append(rfft2(filled))
        scales.append(scale)
    return np.stack(fourier), np.stack(scales)


def proposals(images, mask):
    transformed = transform_fields(images)
    if transformed is None:
        return [], None
    fourier, scales = transformed
    shape = mask.shape
    height, width = shape
    rows, columns = np.indices(shape)
    border = np.minimum.reduce([rows, columns, height - 1 - rows, width - 1 - columns])
    shape_names = ('circle', 'square', 'u')
    sizes = (len(shape_names), len(FAMILIES), height, width)
    peak = np.zeros(sizes, dtype=np.float32)
    index = np.zeros(sizes, dtype=np.uint16)
    bank = template_bank(shape)
    for idx, (template, kernel) in enumerate(bank):
        buffer = int(np.ceil(np.max(np.abs(template.trace)))) + 3
        eligible = mask & (border >= buffer)
        if not eligible.any():
            continue
        scores = np.abs(irfft2(fourier * kernel, s=shape, axes=(-2, -1))) / scales
        kind = shape_names.index(template.shape)
        better = eligible & (scores > peak[kind])
        peak[kind][better] = scores[better]
        index[kind][better] = idx
    choices = {}
    for scores_by_band, index_by_band in zip(peak, index):
        for scores, indices in zip(scores_by_band, index_by_band):
            maxima = (scores >= 0.30) & (scores == maximum_filter(scores, size=7))
            locations = np.argwhere(maxima)
            if not len(locations):
                continue
            strengths = scores[tuple(locations.T)]
            top = np.argsort(strengths)[-12:][::-1]
            for row, column in locations[top]:
                idx = indices[row, column]
                choices[(int(row), int(column), int(idx))] = bank[idx][0]
    return [(row, column, template) for (row, column, _), template in choices.items()], scales


def signed_sectors(image, points, normals):
    positions = points + np.array([0, -1.8, 1.8])[:, None, None] * normals
    values = sample(image, positions).reshape(3, SECTORS, SAMPLES)
    differences = values[:1] - values[1:]
    counts = np.isfinite(differences).sum(axis=2)
    means = np.divide(np.nansum(differences, axis=2), counts,
                      out=np.full(counts.shape, np.nan), where=counts >= 4)
    return np.stack((means.min(axis=0), -means.max(axis=0)))


def sequence_gap(covered, closed):
    gaps = np.tile(~covered, 2) if closed else ~covered
    boundaries = np.flatnonzero(np.r_[True, ~gaps, True])
    return min(len(covered), np.diff(boundaries).max() - 1) / len(covered)


def assess_shape(site, template, images, scales, year, row, column, spectral_match=None):
    points = template.trace + (row, column)
    scale = scales[:, row, column]
    spectra = np.stack([signed_sectors(images[band], points, template.normals) for band in FAMILIES])
    spectra = spectra / scale[:, None, None]
    valid = np.isfinite(spectra).sum(axis=2) >= 10
    mean = np.nansum(np.clip(spectra, -3, 3), axis=2) / SECTORS
    covered = spectra > 0.12
    completeness = covered.mean(axis=2)
    groups = 4 if template.shape == 'square' else 3
    spread = covered.reshape(len(FAMILIES), 2, groups, -1).sum(axis=3).min(axis=2)
    preferred = valid & (mean >= 0.25) & (completeness >= 0.58) & (spread >= 1)
    if not preferred.any():
        return None
    gaps = np.array([[sequence_gap(sign, template.shape != 'u') for sign in band] for band in covered])
    preferred &= gaps <= 0.25
    if not preferred.any():
        return None
    qualified_bands = preferred.any(axis=1)
    if spectral_match is not None:
        band, sign = spectral_match
        row_index = FAMILIES.index(band)
        sign_index = (1, -1).index(sign)
        if not preferred[row_index, sign_index]:
            return None
        preferred[:] = False
        preferred[row_index, sign_index] = True
    exact = mean * completeness * (1 - gaps)
    band_number, polarity = np.unravel_index(np.argmax(np.where(preferred, exact, -np.inf)), exact.shape)
    band = FAMILIES[band_number]
    sign = (1, -1)[polarity]
    other = [FAMILIES[i] for i in range(len(FAMILIES)) if i != band_number and qualified_bands[i]]
    alt = next((item for item in other if (item == 'VIS') != (band == 'VIS')), '')
    return dict(id=site['id'], region=site.get('region', ''), loss_year=site.get('loss_year', ''),
                year=year, row=row, column=column, shape=template.shape, variant=template.variant,
                radius_m=template.radius, angle_deg=template.angle,
                score=float(exact[band_number, polarity]), band=band, sign=sign,
                completeness=float(completeness[band_number, polarity]),
                gap=float(gaps[band_number, polarity]),
                sector_strength=float(mean[band_number, polarity]), alt_band=alt, repeat_year='',
                template=template)


def contrast_line(image, positions, normal, sign):
    lines = positions + np.array([0, -1.8, 1.8])[:, None, None] * normal
    trace, left, right = sample(image, lines) * sign
    return np.minimum(trace - left, trace - right)


def modern_filters(candidate, images, water, patch, scales, exposed):
    template = candidate['template']
    center = np.array([candidate['row'], candidate['column']])
    points = template.trace + center
    normals = template.normals
    if exposed is not None:
        exposed_fraction = float(np.mean(sample(exposed, points) >= 0.5))
        if exposed_fraction < MIN_EXPOSED_TRACE:
            return False
        candidate['open_trace_fraction'] = exposed_fraction
    # Allow 10 m of disagreement from the coarser loss mask, then estimate
    # how often the narrow optical trace is the boundary of the clearing itself.
    footprint = maximum_filter(patch.astype(np.float32), size=3)
    fraction = np.mean(sample(footprint, points) >= 0.5)
    sides = sample(patch.astype(np.float32), points + np.array([-2, 2])[:, None, None] * normals)
    boundary = np.mean(np.abs(sides[0] - sides[1]) >= 0.6)
    if fraction < 0.55 or boundary > 0.45:
        return False
    row, column = np.indices(patch.shape, sparse=True)
    radius = template.radius / PIXEL_METRES
    interior = (row - center[0]) ** 2 + (column - center[1]) ** 2 <= (radius * 0.64) ** 2
    pond = water[interior].mean()
    if pond >= 0.35:
        return False
    band = candidate['band']
    sign = candidate['sign']
    image = images[band]
    noise = scales[FAMILIES.index(band), *center]
    cutoff = max(0.3, candidate['sector_strength'] * 0.75) * noise
    extensions = 0
    for segment in template.sides:
        start, end = segment + center
        direction = end - start
        direction /= np.linalg.norm(direction)
        normal = np.array([-direction[1], direction[0]])
        distance = np.arange(2, 7)
        beyond = np.vstack((start - distance[:, None] * direction,
                            end + distance[:, None] * direction))
        outside = contrast_line(image, beyond, normal, sign).reshape(2, -1)
        extensions += np.count_nonzero(np.mean(outside > cutoff, axis=1) >= 0.8)
    if extensions >= 3:
        return False
    if template.gap_line is not None:
        endpoints = template.gap_line + center
        gap, normal = interpolate_path(endpoints, 12)
        closure = contrast_line(image, gap[2:-2], normal[2:-2], sign)
        if np.mean(closure > cutoff) >= 0.75:
            return False
    candidate.update(patch_trace_fraction=float(fraction), patch_edge_fraction=float(boundary),
                     pond_fraction=float(pond), linear_extensions=int(extensions))
    candidate['score'] *= (1 - 0.75 * boundary) * (1 - pond) * (1 - 0.12 * extensions)
    candidate['score'] *= 1.10 if candidate['alt_band'] else 1
    return True


def scan(site, data, controls=False):
    if controls:
        years = sorted([int(key[2:]) for key in data if key.startswith('N_') and int(key[2:]) >= 2023],
                       reverse=True)
        if not years:
            return []
        patch = np.ones_like(data[f'N_{years[0]}'], dtype=bool)
    else:
        loss_year = int(site['loss_year'])
        mask_key = f'mask_{loss_year}'
        if mask_key not in data:
            raise ValueError(f"Missing {mask_key} in tile {site['id']}.")
        raw = data[mask_key]
        patch = np.isfinite(raw) & (raw == 1)
        years = sorted({min(loss_year + 1, 2026), 2026}, reverse=True)
    if not patch.any():
        return []

    has_exposure = not controls and any(f'open_{year}' in data for year in years)
    seasons = {}
    scored = []
    for year in years:
        exposed = None
        if has_exposure:
            key = f'open_{year}'
            if key not in data:
                continue
            opening = data[key]
            if opening.shape != patch.shape:
                raise ValueError(f"The {key} mask does not match the clearing grid in tile {site['id']}.")
            exposed = (patch & (opening == 1)).astype(np.float32)
        prepared = season_fields(data, year)
        if prepared is None:
            continue
        images, water = prepared
        centers = patch & np.isfinite(images['B8'])
        if exposed is not None:
            centers &= exposed == 1
        if not centers.any():
            continue
        possible, scales = proposals(images, centers)
        if scales is None:
            continue
        seasons[year] = (images, scales, exposed)
        for row, column, template in possible:
            hit = assess_shape(site, template, images, scales, year, row, column)
            if hit is not None and modern_filters(hit, images, water, patch, scales, exposed):
                scored.append(hit)

    for candidate in scored:
        for year, (images, scales, exposed) in seasons.items():
            if year == candidate['year']:
                continue
            center = (candidate['row'], candidate['column'])
            if exposed is not None:
                points = candidate['template'].trace + center
                if exposed[center] != 1 or np.mean(sample(exposed, points) >= 0.5) < MIN_EXPOSED_TRACE:
                    continue
            repeat = assess_shape(site, candidate['template'], images, scales, year,
                                  *center, (candidate['band'], candidate['sign']))
            if repeat is not None:
                candidate['repeat_year'] = year
                candidate['score'] *= 1.30
                break
    scored.sort(key=lambda candidate: candidate['score'], reverse=True)
    kept = []
    for candidate in scored:
        if any(np.hypot(candidate['row'] - prior['row'], candidate['column'] - prior['column'])
               * PIXEL_METRES < 0.62 * max(candidate['radius_m'], prior['radius_m']) for prior in kept):
            continue
        kept.append(candidate)
    return kept


def scan_site(site, chips, controls):
    path = chips / f"{site['id']}_10m.npz"
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as data:
        scored = scan(site, data, controls)
    epsg, west, north = grid_for(site)
    to_lonlat = Transformer.from_crs(epsg, 'EPSG:4326', always_xy=True)
    for candidate in scored:
        x = west + (candidate['column'] + 0.5) * PIXEL_METRES
        y = north - (candidate['row'] + 0.5) * PIXEL_METRES
        longitude, latitude = to_lonlat.transform(x, y)
        candidate['longitude'] = round(longitude, 7)
        candidate['latitude'] = round(latitude, 7)
    return scored


def deduplicate(scored):
    kept = []
    for candidate in sorted(scored, key=lambda value: value['score'], reverse=True):
        lat = candidate['latitude']
        lon = candidate['longitude']
        metre_per_lon = 111_195 * np.cos(np.deg2rad(lat))
        if any(np.hypot((lat - prior['latitude']) * 111_195, (lon - prior['longitude']) * metre_per_lon)
               < 0.62 * max(candidate['radius_m'], prior['radius_m']) for prior in kept):
            continue
        kept.append(candidate)
    return kept


def control_localization(sites, ranked):
    """Compare unconstrained detections with independent traces after ranking."""
    names = {'circle': 'circle', 'square': 'square', 'U-shaped ditch': 'u'}
    results = []
    for site in sites:
        epsg, west, north = grid_for(site)
        project = Transformer.from_crs('EPSG:4326', epsg, always_xy=True)
        hits = [candidate for candidate in ranked if candidate['id'] == site['id']]
        traces = []
        for index, trace in enumerate(site.get('traces', []), 1):
            shape = names.get(trace['shape'])
            if shape is None:
                continue
            x, y = project.transform(*np.asarray(trace['coordinates']).T)
            vertices = np.column_stack(((north - y) / PIXEL_METRES - 0.5,
                                        (x - west) / PIXEL_METRES - 0.5))
            reference, _ = interpolate_path(vertices, 120)
            nearest = None
            for rank, hit in enumerate(hits, 1):
                if hit['shape'] != shape:
                    continue
                points = hit['template'].trace + (hit['row'], hit['column'])
                distances = cdist(reference, points) * PIXEL_METRES
                distance = (distances.min(axis=0).mean() + distances.min(axis=1).mean()) / 2
                if nearest is None or distance < nearest['distance_m']:
                    nearest = dict(distance_m=float(distance), tile_rank=rank, score=hit['score'],
                                   band=hit['band'], year=hit['year'], repeat_year=hit['repeat_year'])
            traces.append(dict(trace_index=index, shape=shape, nearest=nearest))
        results.append(dict(id=site['id'], retained=len(hits), traces=traces))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inventory', type=Path, default=ROOT / 'out' / 'frontier' / 'inventory.json')
    parser.add_argument('--chips', type=Path, default=ROOT / 'out' / 'frontier' / 'chips')
    parser.add_argument('--output', type=Path, default=ROOT / 'out' / 'frontier')
    parser.add_argument('--controls', action='store_true', help='Allow an unmasked known-site benchmark.')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--per-tile', type=int, default=12)
    args = parser.parse_args()
    sites = json.loads(args.inventory.read_text(encoding='utf-8-sig'))
    results = []
    missing = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(scan_site, site, args.chips, args.controls) for site in sites]
        for future in jobs:
            hits = future.result()
            if hits is None:
                missing += 1
            else:
                results.extend(hits[:args.per_tile])
    ranked = deduplicate(results)
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / 'ranked.csv'
    temporary = target.with_suffix('.tmp.csv')
    with temporary.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS, extrasaction='ignore')
        writer.writeheader()
        for rank, row in enumerate(ranked, 1):
            writer.writerow(dict(row, rank=rank))
    temporary.replace(target)
    if args.controls:
        report = dict(retained=len(ranked), per_tile_cap=args.per_tile,
                      retained_by_shape={shape: sum(hit['shape'] == shape for hit in ranked)
                                         for shape in ('circle', 'square', 'u')},
                      sites=control_localization(sites, ranked))
        (args.output / 'localization.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(f'{len(sites) - missing} tiles scored, {missing} unavailable, {len(ranked)} distinct shapes retained.')


if __name__ == '__main__':
    main()
