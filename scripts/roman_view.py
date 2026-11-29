"""Hillshade + local relief picture of a BNG box. usage: roman_view.py e n half_m name"""
import sys
import numpy as np
from PIL import Image
import roman_lib as L

e, n, half, name = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
z, e0, ntop = L.dtm(e - half, n - half, e + half, n + half)
print("shape", z.shape, "nan%", round(100 * np.isnan(z).mean(), 1), "z", np.nanmin(z), np.nanmax(z))
hs = L.hillshade(z)
lr = np.clip(L.local_relief(z, 10) / 0.6, -1, 1) * 0.5 + 0.5
L.OUT.mkdir(parents=True, exist_ok=True)
img = (np.clip(0.55 * hs + 0.45 * lr, 0, 1) * 255).astype("uint8")
Image.fromarray(img).save(L.OUT / f"{name}.jpg", quality=88)
print(L.OUT / f"{name}.jpg")
