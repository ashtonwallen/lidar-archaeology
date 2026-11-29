import csv, glob, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
from ohio_lib import read_spot
rows = []
for f in glob.glob('../ohio/scan/*.csv'):
    rows += list(csv.DictReader(open(f)))
F = lambda r, k: float(r[k] or 0)
rows = [r for r in rows if F(r,'developed') < 0.10 and F(r,'water') < 0.15 and F(r,'dev_open') < 0.4
        and F(r,'edge_m') > 1.8 * F(r,'radius_m') + 10]
print(len(rows), 'rings to measure', flush=True)
def feat(r):
    R = F(r,'radius_m'); step = 2 if R > 60 else 1
    try:
        z = read_spot(F(r,'lon'), F(r,'lat'), 1.75 * R, step)[0].astype('float64')
    except Exception as e:
        return r, None
    h, w = z.shape; yy, xx = np.mgrid[:h, :w]
    d = np.hypot(yy - h / 2, xx - w / 2) * step
    ins = d < 0.6 * R; out = (d > 1.3 * R) & (d < 1.7 * R)
    gy, gx = np.gradient(z); g = np.hypot(gy, gx) / step
    ok = np.isfinite(z)
    if (ins & ok).sum() < 20 or (out & ok).sum() < 20: return r, None
    level = np.nanmedian(z[ins & ok]) - np.nanmedian(z[out & ok])
    flat = float((g[ins & ok] < 1e-4).mean())
    rough = float(np.nanmedian(g[ins & ok]))
    return r, (round(float(level), 3), round(flat, 3), round(rough, 4))
done = []
with ThreadPoolExecutor(6) as ex:
    for i, (r, f) in enumerate(ex.map(feat, rows)):
        if f: r['level'], r['flat'], r['in_slope'] = f; done.append(r)
        if i % 100 == 0: print(i, flush=True)
w = csv.DictWriter(open('../ohio/out/rings_pond.csv', 'w', newline=''), fieldnames=list(done[0].keys()))
w.writeheader(); w.writerows(done); print('measured', len(done))
