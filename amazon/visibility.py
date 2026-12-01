"""Compare published ditch traces with the same shapes shifted across nearby land."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from pyproj import Transformer
from scipy.ndimage import map_coordinates

from composites import BANDS, ROOT, SIZE, YEARS, grid_for


DISCOVERY = (2021, 2023, 2025)
CONFIRMATION = (2024, 2026)
DIFFERENCES = ((2025, 2021), (2026, 2023))
GRID_SHIFTS = np.arange(-420, 421, 70)
MIN_CLEAR = 3
SECTORS = 12


def sample_trace(trace, transform):
    longitude, latitude = np.array(trace['coordinates']).T
    x, y = transform.transform(longitude, latitude)
    vertices = np.column_stack((x, y))
    lengths = np.linalg.norm(np.diff(vertices, axis=0), axis=1)
    distance = np.r_[0, np.cumsum(lengths)]
    # Equal distance samples organized into equally long, contiguous sectors.
    per_sector = max(3, int(round(distance[-1] / (SECTORS * 8))))
    step = distance[-1] / (SECTORS * per_sector)
    along = (np.arange(SECTORS * per_sector) + 0.5) * step

    def interpolate(offset):
        return np.column_stack([np.interp(along + offset, distance, axis) for axis in (x, y)])

    centers = interpolate(0)
    tangent = interpolate(6) - interpolate(-6)
    normals = np.column_stack((-tangent[:, 1], tangent[:, 0]))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    return vertices, centers, normals, per_sector


def eligible_shifts(centers, west, north):
    shifts = np.array([(x, y) for x in GRID_SHIFTS for y in GRID_SHIFTS if np.hypot(x, y) >= 210])
    extents = shifts[:, None, :] + centers
    fits = ((extents[:, :, 0].min(axis=1) >= west + 45)
            & (extents[:, :, 0].max(axis=1) <= west + SIZE - 45)
            & (extents[:, :, 1].min(axis=1) >= north - SIZE + 45)
            & (extents[:, :, 1].max(axis=1) <= north - 45))
    return np.vstack((np.zeros((1, 2)), shifts[fits]))


def sample(image, xy, west, north, resolution):
    columns = (xy[..., 0] - west) / resolution - 0.5
    rows = (north - xy[..., 1]) / resolution - 0.5
    return map_coordinates(image, [rows, columns], order=1, mode='constant', cval=np.nan)


def contrast(image, centers, normals, shifts, west, north, resolution, per_sector):
    flank = 20 if resolution == 10 else 30
    transects = centers[None, None, ...] + shifts[:, None, None, :]
    transects = transects + np.array([0, -flank, flank])[None, :, None, None] * normals
    values = sample(image, transects, west, north, resolution).reshape(len(shifts), 3, SECTORS, per_sector)
    differences = values[:, :1] - values[:, 1:]
    counts = np.isfinite(differences).sum(axis=-1)
    sums = np.nansum(differences, axis=-1)
    return np.divide(sums, counts, out=np.full_like(sums, np.nan), where=counts >= per_sector * 0.75)


def standardized_scores(contrasts, eligible):
    # Both flanks must support the same sign, which penalizes edges on a slope.
    signed = np.stack((contrasts.min(axis=1), -contrasts.max(axis=1)), axis=1)
    valid = np.isfinite(signed).sum(axis=-1)
    score = np.divide(np.nansum(signed, axis=-1), valid,
                      out=np.full(valid.shape, np.nan), where=valid >= 10)
    baseline = score[1:][eligible[1:]]
    if len(baseline) < 20:
        return np.full_like(score, np.nan), np.zeros_like(score)
    midpoint = np.nanmedian(baseline, axis=0)
    mad = np.nanmedian(np.abs(baseline - midpoint), axis=0)
    magnitude = np.divide(score - midpoint, 1.4826 * mad,
                          out=np.full_like(score, np.nan), where=mad > 0)
    coverage = (signed > 0).sum(axis=-1) / SECTORS
    return magnitude, coverage


def evaluate(study, phases, shifts, eligible):
    bands = sorted({band for band, _ in study})
    discovery = np.stack([np.mean([study[band, year][0] for year in phases[0]], axis=0) for band in bands], axis=1)
    safe = np.where(np.isfinite(discovery), discovery, -np.inf).reshape(len(shifts), -1)
    chosen = np.argmax(safe, axis=1)
    initial = safe[np.arange(len(shifts)), chosen]
    confirm = np.stack([np.stack([study[band, year][0] for band in bands], axis=1)
                        for year in phases[1]], axis=1).reshape(len(shifts), len(phases[1]), -1)
    cover = np.stack([np.stack([study[band, year][1] for band in bands], axis=1)
                      for year in phases[1]], axis=1).reshape(len(shifts), len(phases[1]), -1)
    confirmation = np.take_along_axis(confirm, chosen[:, None, None], axis=2).squeeze(axis=2)
    completion = np.take_along_axis(cover, chosen[:, None, None], axis=2).squeeze(axis=2)
    candidate = confirmation.mean(axis=1)
    valid_decoys = np.isfinite(candidate) & np.isfinite(initial) & eligible
    valid_decoys[0] = False
    decoy_values = candidate[valid_decoys]
    quantile = 100.0 * np.mean(decoy_values < candidate[0]) if len(decoy_values) and np.isfinite(candidate[0]) else None
    passes = bool(eligible[0] and len(decoy_values) >= 20 and quantile is not None and quantile >= 95
                  and initial[0] >= 2 and np.all(confirmation[0] >= 1.5) and np.all(completion[0] >= 0.60))
    return {
        'band': bands[chosen[0] // 2],
        'polarity': 'bright/high' if chosen[0] % 2 == 0 else 'dark/low',
        'discovery_z': initial[0],
        'confirmation_z': confirmation[0].tolist(),
        'confirmation_fraction': completion[0].tolist(),
        'decoys': len(decoy_values),
        'confirmation_percentile': quantile,
        'passes_numeric_gate': passes,
    }


def prepare_chips(site, chip_dir):
    images = {}
    counts = {}
    for resolution, bands in BANDS.items():
        with np.load(chip_dir / f"{site['id']}_{resolution}m.npz", allow_pickle=False) as arrays:
            for year in YEARS:
                count = arrays[f'N_{year}']
                counts[resolution, year] = count
                for band in bands:
                    images[band, year] = np.where(count >= MIN_CLEAR, arrays[f'{band}_{year}'], np.nan)
    return images, counts


def study_trace(trace, vertices, centers, normals, per_sector, images, counts, west, north):
    shifts = eligible_shifts(centers, west, north)
    samples = centers + shifts[:, None, :]
    ndvi = sample(images['NDVI', 2026], samples, west, north, 10)
    ndmi = sample(images['NDMI', 2026], samples, west, north, 20)
    eligible = (np.isfinite(ndvi).mean(axis=1) >= 0.9) & (np.isfinite(ndmi).mean(axis=1) >= 0.9)
    median_ndvi = np.nanmedian(ndvi, axis=1)
    # Keep decoys in comparable vegetation, including atypical pasture condition at the site.
    eligible &= np.abs(median_ndvi - median_ndvi[0]) <= 0.12
    annual = {}
    differences = {}
    for resolution, bands in BANDS.items():
        for band in bands:
            for year in YEARS:
                values = contrast(images[band, year], centers, normals, shifts, west, north, resolution, per_sector)
                annual[band, year] = standardized_scores(values, eligible)
            for after, before in DIFFERENCES:
                delta = images[band, after] - images[band, before]
                values = contrast(delta, centers, normals, shifts, west, north, resolution, per_sector)
                differences[band, after] = standardized_scores(values, eligible)
    return {
        'shape': trace['shape'],
        'perimeter_m': np.linalg.norm(np.diff(vertices, axis=0), axis=1).sum(),
        'clear_observations': {f'{resolution}m': [
            int(np.nanmedian(sample(counts[resolution, year], centers, west, north, resolution)))
            for year in YEARS] for resolution in BANDS},
        'annual': evaluate(annual, (DISCOVERY, CONFIRMATION), shifts, eligible),
        'change': evaluate(differences, ((DIFFERENCES[0][0],), (DIFFERENCES[1][0],)), shifts, eligible),
    }


def display_limits(image, extent):
    x0, x1, y0, y1 = extent
    core = (slice(int(y0), int(y1)), slice(int(x0), int(x1)))
    return np.nanpercentile(image[core], [3, 97])


def plot_control(site, images, traces, results, west, north, output):
    all_vertices = np.concatenate(traces)
    left, bottom = all_vertices.min(axis=0) - 95
    right, top = all_vertices.max(axis=0) + 95
    source_extent = (west, west + SIZE, north - SIZE, north)
    best = max(results, key=lambda row: row['annual']['discovery_z'])['annual']['band']
    strongest_change = max(results, key=lambda row: row['change']['discovery_z'])['change']['band']
    display_bands = tuple(dict.fromkeys((best, 'NDVI', 'NDMI')))
    panels = [(f'{band} · {year}', images[band, year], 10 if band in BANDS[10] else 20)
              for year in (2024, 2026) for band in display_bands]
    panels.extend((f'Δ {strongest_change} · {after} − {before}',
                   images[strongest_change, after] - images[strongest_change, before],
                   10 if strongest_change in BANDS[10] else 20) for after, before in DIFFERENCES)

    rgb = []
    for band in ('B4', 'B3', 'B2'):
        data = images[band, 2026]
        lo, hi = display_limits(data, [(left - west) / 10, (right - west) / 10,
                                       (north - top) / 10, (north - bottom) / 10])
        rgb.append(np.clip((data - lo) / max(hi - lo, 0.001), 0, 1))
    panels.insert(0, ('RGB · 2026', np.stack(rgb, axis=-1), 10))

    fig, axes = plt.subplots(2, len(panels), figsize=(2.08 * len(panels), 4.5), layout='constrained')
    for column, (title, data, resolution) in enumerate(panels):
        options = {}
        if data.ndim == 2:
            core = ((left - west) / resolution, (right - west) / resolution,
                    (north - top) / resolution, (north - bottom) / resolution)
            lo, hi = display_limits(data, core)
            options = {'cmap': 'gray', 'vmin': lo, 'vmax': hi}
        for row in range(2):
            ax = axes[row, column]
            ax.imshow(data, extent=source_extent, interpolation='nearest', **options)
            if row == 1:
                for vertices in traces:
                    ax.plot(*vertices.T, color='#f58c36', linewidth=0.9, alpha=0.85)
            else:
                ax.set_title(title, fontsize=10)
            ax.set_xlim(left, right)
            ax.set_ylim(bottom, top)
            ax.set_axis_off()
    axes[0, 0].plot([left + 14, left + 114], [bottom + 18] * 2, color='white', lw=2)
    axes[0, 0].text(left + 14, bottom + 25, '100 m', color='white', fontsize=8)
    fig.suptitle(f"{site['name']} | Published traces in lower row", fontsize=12)
    fig.savefig(output / f"{site['id']}.png", dpi=120)
    plt.close(fig)


def json_value(value):
    if isinstance(value, dict):
        return {key: json_value(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_value(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--controls', type=Path, default=ROOT / 'inputs' / 'controls.json')
    parser.add_argument('--chips', type=Path, default=ROOT / 'out' / 'chips')
    parser.add_argument('--output', type=Path, default=ROOT / 'out' / 'visibility')
    parser.add_argument('--no-sheets', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    sites = json.loads(args.controls.read_text(encoding='utf-8-sig'))
    reports = []
    for site in sites:
        epsg, west, north = grid_for(site)
        transform = Transformer.from_crs('EPSG:4326', epsg, always_xy=True)
        images, counts = prepare_chips(site, args.chips)
        traces = []
        scores = []
        for trace in site['traces']:
            vertices, centers, normals, per_sector = sample_trace(trace, transform)
            traces.append(vertices)
            scores.append(study_trace(trace, vertices, centers, normals, per_sector, images, counts, west, north))
        reports.append({'id': site['id'], 'name': site['name'], 'traces': scores})
        if not args.no_sheets and traces:
            plot_control(site, images, traces, scores, west, north, args.output)
    (args.output / 'scores.json').write_text(json.dumps(json_value(reports), indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
