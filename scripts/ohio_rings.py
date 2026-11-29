"""Ring detector for faint circular banks or ditches in terrain. Works on a grid of `px` metres."""
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import fftconvolve

RADII = [round(12 * 1.12 ** k, 1) for k in range(26)]   # 12 m to ~205 m
NSEC = 24

def band(z, px):
    """Relief between ~4 m and ~25 m scale, with strong slopes clipped so road cuts do not dominate."""
    zf = np.where(np.isnan(z), np.nanmedian(z), z)
    b = ndi.gaussian_filter(zf, 2.0 / px) - ndi.gaussian_filter(zf, 14.0 / px)
    return np.clip(b, -0.6, 0.6)

def _annulus(r_px, w_px):
    n = int(np.ceil(r_px + 3.5 * w_px)); yy, xx = np.mgrid[-n:n + 1, -n:n + 1]; d = np.hypot(yy, xx)
    ring = (np.abs(d - r_px) <= w_px / 2).astype("float32")
    side = (((d >= r_px - 3 * w_px) & (d < r_px - w_px)) | ((d > r_px + w_px) & (d <= r_px + 3 * w_px))).astype("float32")
    return ring / ring.sum() - side / side.sum()

def detect(z, px=2.0, sign=+1, min_score=4.0):
    """Return ring candidates: dicts with row, col, radius_m, contrast (m), completeness (0-1), score."""
    b = band(z, px) * sign
    bad = ndi.binary_dilation(np.isnan(z), iterations=3)
    bc = np.clip(b, -0.15, 0.15)                                           # clip so one road cut does not set the noise level
    noise = np.sqrt(np.maximum(ndi.uniform_filter(bc * bc, int(300 / px)), 0)) + 0.015
    # Enclosures were built on flat terraces and plains. Skip sloping or rough ground: gullies and banks there
    # trace arcs by chance, and it is most of the computing cost.
    zf = np.where(np.isnan(z), np.nanmedian(z), z)
    gy, gx = np.gradient(ndi.gaussian_filter(zf, 15.0 / px), px)
    slope = ndi.uniform_filter(np.hypot(gx, gy), int(200 / px))
    braw = ndi.gaussian_filter(zf, 2.0 / px) - ndi.gaussian_filter(zf, 14.0 / px)
    rough = np.sqrt(np.maximum(ndi.uniform_filter(np.clip(braw, -2, 2) ** 2, int(200 / px)), 0))
    flat = (slope < 0.03) & (rough < 0.22)
    best = np.full(b.shape, -np.inf, dtype="float32"); arg = np.zeros(b.shape, dtype="int8")
    for k, r in enumerate(RADII):
        w = max(4.0, 0.12 * r) / px
        c = (fftconvolve(b, _annulus(r / px, w), mode="same") / noise * np.sqrt(2 * np.pi * (r / px) * w)).astype("float32")
        m = c > best; best[m] = c[m]; arg[m] = k
        del c, m
    pk = (best == ndi.maximum_filter(best, size=int(30 / px))) & (best > 8) & ~bad & flat
    out = []
    H, W = z.shape
    ang = np.linspace(0, 2 * np.pi, 720, endpoint=False); sa, ca = np.sin(ang), np.cos(ang)
    cache = {}
    def offsets(rp, w):
        key = (round(rp, 2), round(w, 2))
        if key not in cache:
            rads = [rp - w / 3, rp, rp + w / 3, rp - 2 * w, rp + 2 * w]
            cache[key] = (np.rint(np.outer(rads, sa)).astype(np.int32), np.rint(np.outer(rads, ca)).astype(np.int32))
        return cache[key]
    def sectors(r0, c0, rp, w):
        dy, dx = offsets(rp, w)
        v = b[r0 + dy, c0 + dx]
        on = v[:3].max(axis=0); off = np.maximum(v[3], v[4])          # must beat BOTH sides: a step or slope does not count
        return (on - off).reshape(NSEC, -1).mean(axis=1)
    for r0, c0 in zip(*np.nonzero(pk)):
        k0 = arg[r0, c0]; bestd = None
        cand = [RADII[k] * f for k in (max(k0 - 1, 0), k0, min(k0 + 1, len(RADII) - 1)) for f in (0.96, 1.0, 1.04)]
        def tryit(rr, cc, R):
            rp = R / px; w = max(4.0, 0.12 * R) / px; m = int(rp + 4 * w) + 4
            if rr - m < 0 or cc - m < 0 or rr + m >= H or cc + m >= W: return None
            d = sectors(rr, cc, rp, w); return (np.percentile(d, 25), d, rr, cc, R)
        # coarse pass on a wide grid of centres, then a fine pass around the best one
        span = max(2, int(0.08 * RADII[k0] / px))
        for R in cand[1::3]:
            for dr in range(-span, span + 1, max(1, span // 2)):
                for dc in range(-span, span + 1, max(1, span // 2)):
                    t = tryit(r0 + dr, c0 + dc, R)
                    if t and (bestd is None or t[0] > bestd[0]): bestd = t
        if bestd is None or (bestd[1] > 0.015).mean() < 0.5: continue
        _, _, r1, c1, _ = bestd
        for R in cand:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    t = tryit(r1 + dr, c1 + dc, R)
                    if t and t[0] > bestd[0]: bestd = t
        if bestd is None: continue
        q, d, rr, cc, R = bestd
        thr = max(0.02, 0.35 * float(noise[rr, cc]))
        ok = d > thr; comp = float(ok.mean())
        fail = np.concatenate([~ok, ~ok]); run = mx = 0
        for f in fail:
            run = run + 1 if f else 0; mx = max(mx, run)
        gap = min(mx, NSEC) / NSEC
        if comp >= 0.8 and gap <= 0.13 and q > 0.015:
            score = float(np.median(d) / (noise[rr, cc]) * comp * np.sqrt(R))
            out.append({"r": int(rr), "c": int(cc), "radius_m": round(float(R), 1), "contrast": round(float(np.median(d)), 3),
                        "complete": round(comp, 2), "gap": round(gap, 2), "noise": round(float(noise[rr, cc]), 3),
                        "score": round(score, 2), "sign": sign})
    # keep the best of overlapping detections
    out.sort(key=lambda o: -o["score"]); keep = []
    for o in out:
        if all(np.hypot(o["r"] - k["r"], o["c"] - k["c"]) * px > 0.5 * max(o["radius_m"], k["radius_m"]) for k in keep): keep.append(o)
    return keep
