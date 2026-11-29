"""Close-up: local relief only, strong stretch. usage: roman_chip.py E N HALF NAME [stretch_m] [sigma]"""
import sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
import roman_lib as L

e, n, half, name = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
st = float(sys.argv[5]) if len(sys.argv) > 5 else 0.25
sg = float(sys.argv[6]) if len(sys.argv) > 6 else 8
z, e0, ntop = L.dtm(e - half, n - half, e + half, n + half)
lr = L.local_relief(z, sg)
lr = ndi.gaussian_filter(lr, 0.7)
hs = (L.hillshade(z, 315, 30, 6) + L.hillshade(z, 45, 30, 6)) / 2
img = np.clip(0.65 * (np.clip(lr / st, -1, 1) * 0.5 + 0.5) + 0.35 * hs, 0, 1)
im = Image.fromarray((img * 255).astype("uint8"))
if im.width < 1400:
    k = 1400 // im.width + 1
    im = im.resize((im.width * k, im.height * k), Image.BICUBIC)
im.save(L.OUT / f"{name}.jpg", quality=90)
print(L.OUT / f"{name}.jpg", im.size, "origin E", e0, "N top", ntop)
