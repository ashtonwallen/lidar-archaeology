"""Find long straight low ridges (Roman road aggers) in 1 m lidar.

Method: local relief (elevation minus smoothed elevation), then for each
compass direction a matched filter that wants a ridge roughly 6-15 m wide.
A "long line" score then asks how much of a 500 m straight run is ridge.
Lines that sit on a modern road, track, railway, stream or mapped hedge
(OpenStreetMap) are dropped.

usage: roman_detect.py box  E N HALF NAME      square box, for testing
       roman_detect.py road FID [HALF]         corridor along an Itiner-e line
"""
from __future__ import annotations

import csv
import sys

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

import roman_lib as L

ANGLES = np.arange(0, 180, 2.0)
SIG = 3.0      # cross-profile sigma, m
RUN = 500      # straight run tested, m
THR = 0.05     # ridge strength that counts, m
COV = 0.55     # share of the run that must be ridge


def ridge_response(z):
    """Returns (ridge strength, long-line coverage 0..1, direction deg)."""
    lr = np.clip(L.local_relief(z, 10.0), -1.5, 1.5)
    ok = (~np.isnan(z)).astype("float32")
    best = np.zeros(z.shape, "float32")
    cover = np.zeros(z.shape, "float32")
    cang = np.zeros(z.shape, "float32")
    k = int(3 * SIG)
    for a in ANGLES:
        rot = a - 90  # features running along bearing `a` end up along rows
        r = ndi.rotate(lr, rot, reshape=False, order=1, mode="constant", cval=0)
        v = ndi.rotate(ok, rot, reshape=False, order=1, mode="constant", cval=0) > 0.99
        c = ndi.gaussian_filter1d(r, SIG, axis=0)
        ridge = c - 0.5 * (np.roll(c, k, 0) + np.roll(c, -k, 0))
        m = ndi.uniform_filter1d(ridge, 40, axis=1)
        hot = ((m > THR) & v).astype("float32")
        cv = ndi.uniform_filter1d(hot, RUN, axis=1)
        # coverage only counts where the cell itself is on the ridge
        cv = cv * ndi.maximum_filter1d(hot, 60, axis=1)
        for src, dst, is_cov in ((m * v, best, False), (cv, cover, True)):
            back = ndi.rotate(src, -rot, reshape=False, order=1, mode="constant", cval=0)
            upd = back > dst
            dst[upd] = back[upd]
            if is_cov:
                cang[upd] = a
    return best, cover, cang


def lines_from(cover, cang, min_len=300):
    out = []
    strong = cover > COV
    for a0 in np.arange(0, 180, 10.0):
        da = np.abs(((cang - a0 + 90) % 180) - 90)
        mask = strong & (da <= 7)
        mask = ndi.binary_closing(mask, np.ones((7, 7)))
        lab, _ = ndi.label(mask, np.ones((3, 3)))
        for i, sl in enumerate(ndi.find_objects(lab), 1):
            rr, cc = np.nonzero(lab[sl] == i)
            if rr.size < 150:
                continue
            pts = np.column_stack([cc + sl[1].start, rr + sl[0].start]).astype(float)
            mu = pts.mean(0)
            _, _, vt = np.linalg.svd(pts - mu, full_matrices=False)
            t = (pts - mu) @ vt[0]
            off = (pts - mu) @ vt[1]
            length = float(t.max() - t.min())
            if length < min_len or np.std(off) > 12:
                continue
            c0, c1 = mu + vt[0] * t.min(), mu + vt[0] * t.max()
            brg = float(np.degrees(np.arctan2(c1[0] - c0[0], -(c1[1] - c0[1]))) % 180)
            out.append(dict(c0=c0, c1=c1, length=length, wobble=float(np.std(off)), bearing=brg))
    # drop near-duplicates from neighbouring angle bins
    out.sort(key=lambda l: -l["length"])
    keep = []
    for ln in out:
        mid = (ln["c0"] + ln["c1"]) / 2
        dup = False
        for k in keep:
            d = k["c1"] - k["c0"]
            d = d / np.linalg.norm(d)
            rel = mid - k["c0"]
            along, across = rel @ d, abs(rel[0] * d[1] - rel[1] * d[0])
            if across < 15 and -20 < along < k["length"] + 20 and abs(((ln["bearing"] - k["bearing"] + 90) % 180) - 90) < 8:
                dup = True
                break
        if not dup:
            keep.append(ln)
    return keep


def line_cells(ln, shape, step=2.0):
    n = max(2, int(ln["length"] / step))
    x = np.linspace(ln["c0"][0], ln["c1"][0], n).round().astype(int)
    y = np.linspace(ln["c0"][1], ln["c1"][1], n).round().astype(int)
    g = (x >= 0) & (x < shape[1]) & (y >= 0) & (y < shape[0])
    return y[g], x[g]


def analyse(z, e0, ntop):
    best, cover, cang = ridge_response(z)
    lines = lines_from(cover, cang)
    modern = L.modern_mask(z.shape, e0, ntop)
    for ln in lines:
        y, x = line_cells(ln, z.shape)
        ln["modern"] = float(modern[y, x].mean()) if y.size else 1.0
        ln["strength"] = float(np.median(best[y, x])) if y.size else 0.0
        mid = (ln["c0"] + ln["c1"]) / 2
        ln["edge"] = bool(min(mid[0], mid[1], z.shape[1] - mid[0], z.shape[0] - mid[1]) < 45)
        ln["e0"], ln["n0"] = e0 + ln["c0"][0], ntop - ln["c0"][1]
        ln["e1"], ln["n1"] = e0 + ln["c1"][0], ntop - ln["c1"][1]
    lines = [ln for ln in lines if not ln["edge"]]
    return best, cover, lines, modern


def picture(z, lines, path, extra=None, modern=None, scale=1):
    hs = L.hillshade(z)
    lr = np.clip(L.local_relief(z, 10) / 0.6, -1, 1) * 0.5 + 0.5
    g = (np.clip(0.55 * hs + 0.45 * lr, 0, 1) * 255).astype("uint8")
    im = Image.fromarray(np.dstack([g, g, g]))
    d = ImageDraw.Draw(im)
    for k, ln in enumerate(lines):
        col = (120, 120, 255) if ln["modern"] > 0.4 else (255, 60, 60)
        # draw offset to one side so the ridge itself stays visible
        v = ln["c1"] - ln["c0"]
        nrm = np.array([-v[1], v[0]]) / (np.linalg.norm(v) + 1e-9) * 14
        d.line([tuple(ln["c0"] + nrm), tuple(ln["c1"] + nrm)], fill=col, width=2)
        d.text(tuple(ln["c0"] + nrm * 2), str(k), fill=(255, 255, 0))
    if extra is not None:
        d.line([tuple(p) for p in extra], fill=(0, 255, 255), width=2)
    if scale != 1:
        im = im.resize((im.width // scale, im.height // scale), Image.LANCZOS)
    im.save(path, quality=88)


def report(lines):
    for k, ln in enumerate(lines):
        print(f"{k:2d} len {ln['length']:5.0f}  wobble {ln['wobble']:4.1f}  str {ln['strength']:.2f}  "
              f"brg {ln['bearing']:5.1f}  modern {ln['modern']:.2f}  "
              f"E{ln['e0']:.0f} N{ln['n0']:.0f} -> E{ln['e1']:.0f} N{ln['n1']:.0f}")


def run_box(e, n, half, name):
    z, e0, ntop = L.dtm(e - half, n - half, e + half, n + half)
    best, cover, lines, modern = analyse(z, e0, ntop)
    report(lines)
    L.OUT.mkdir(parents=True, exist_ok=True)
    picture(z, lines, L.OUT / f"{name}_det.jpg", scale=2 if z.shape[0] > 2400 else 1)


def run_road(fid, half=600.0, win=2000.0):
    parts = [r for r in L.roads() if r["fid"] == fid]
    rows = []
    for r in parts:
        xy = r["xy"]
        seg = np.diff(xy, axis=0)
        cum = np.concatenate([[0], np.cumsum(np.hypot(seg[:, 0], seg[:, 1]))])
        total = cum[-1]
        rb = float(np.degrees(np.arctan2(xy[-1, 0] - xy[0, 0], xy[-1, 1] - xy[0, 1])) % 180)
        print(f"road {fid} part {r['part']} {r['name']} {r['cert']} {total:.0f} m bearing {rb:.0f}")
        nwin = max(1, int(np.ceil(total / win)))
        for w in range(nwin):
            s = (w + 0.5) * total / nwin
            cx = np.interp(s, cum, xy[:, 0])
            cy = np.interp(s, cum, xy[:, 1])
            h = max(half, total / nwin / 2 + 150)
            z, e0, ntop = L.dtm(cx - h, cy - h, cx + h, cy + h)
            if np.isnan(z).mean() > 0.6:
                print(f" win {w}: no lidar")
                continue
            best, cover, lines, modern = analyse(z, e0, ntop)
            line_px = np.column_stack([xy[:, 0] - e0, ntop - xy[:, 1]])
            name = f"road{fid}_p{r['part']}_w{w:02d}"
            picture(z, lines, L.OUT / f"{name}.jpg", extra=line_px, scale=2 if z.shape[0] > 2400 else 1)
            print(f" win {w} centre E{cx:.0f} N{cy:.0f}: {len(lines)} lines")
            for k, ln in enumerate(lines):
                dbr = abs(((ln["bearing"] - rb + 90) % 180) - 90)
                rows.append(dict(win=name, k=k, length=round(ln["length"]), wobble=round(ln["wobble"], 1),
                                 strength=round(ln["strength"], 3), bearing=round(ln["bearing"], 1),
                                 off_bearing=round(dbr, 1), modern=round(ln["modern"], 2),
                                 e0=round(ln["e0"]), n0=round(ln["n0"]), e1=round(ln["e1"]), n1=round(ln["n1"])))
    if rows:
        f = L.OUT / f"road{fid}_lines.csv"
        with open(f, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        cand = [x for x in rows if x["modern"] < 0.2 and x["off_bearing"] < 20
                and x["strength"] >= 0.10 and x["wobble"] < 6 and x["length"] >= 350]
        cand.sort(key=lambda x: -x["length"] * x["strength"])
        print(f"{len(rows)} lines, {len(cand)} candidates")
        for i, x in enumerate(cand[:8]):
            print("  ", i, x["win"], x["k"], "len", x["length"], "str", x["strength"], "brg", x["bearing"],
                  "modern", x["modern"], f"E{x['e0']} N{x['n0']} -> E{x['e1']} N{x['n1']}")
            cx, cy = (x["e0"] + x["e1"]) / 2, (x["n0"] + x["n1"]) / 2
            h = max(300, x["length"] / 2 + 120)
            z, e0, ntop = L.dtm(cx - h, cy - h, cx + h, cy + h)
            lr = ndi.gaussian_filter(L.local_relief(z, 8), 0.7)
            hs = (L.hillshade(z, 315, 30, 6) + L.hillshade(z, 45, 30, 6)) / 2
            g = np.clip(0.65 * (np.clip(lr / 0.3, -1, 1) * 0.5 + 0.5) + 0.35 * hs, 0, 1)
            g = (g * 255).astype("uint8")
            im = Image.fromarray(np.dstack([g, g, g]))
            d = ImageDraw.Draw(im)
            a = np.array([x["e0"] - e0, ntop - x["n0"]]); b = np.array([x["e1"] - e0, ntop - x["n1"]])
            v = b - a; nrm = np.array([-v[1], v[0]]) / (np.linalg.norm(v) + 1e-9) * 25
            for sgn in (1, -1):  # tick marks either side, ridge left clear
                d.line([tuple(a + sgn * nrm), tuple(a + sgn * nrm * 1.8)], fill=(255, 60, 60), width=3)
                d.line([tuple(b + sgn * nrm), tuple(b + sgn * nrm * 1.8)], fill=(255, 60, 60), width=3)
            k = max(1, 1500 // im.width)
            if k > 1:
                im = im.resize((im.width * k, im.height * k), Image.BICUBIC)
            im.save(L.OUT / f"cand_road{fid}_{i}.jpg", quality=88)


if __name__ == "__main__":
    L.OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "box":
        run_box(float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5])
    else:
        run_road(int(sys.argv[2]), float(sys.argv[3]) if len(sys.argv) > 3 else 600.0)
