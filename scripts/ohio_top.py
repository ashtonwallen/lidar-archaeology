import csv, subprocess, sys
from PIL import Image
rows = list(csv.DictReader(open('../ohio/out/ranked.csv')))[:12]
ims = []
for i, r in enumerate(rows):
    R = float(r['radius_m']); half = int(max(2.2 * R, 140))
    out = f'../ohio/out/top/t{i:02d}.jpg'
    step = 2 if half > 300 else 1
    p = subprocess.run([sys.executable, 'ohio_chip.py', out, r['lon'], r['lat'], str(half), f"#{i} R{R:.0f} s{r['sign']}", str(step)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    if p.returncode: print(i, 'fail', p.stderr[-300:]); continue
    im = Image.open(out); im.thumbnail((900, 900)); ims.append(im)
for k in range(0, len(ims), 6):
    g = ims[k:k+6]
    W = max(i.width for i in g); H = sum(i.height for i in g)
    m = Image.new('RGB', (W, H), 'white'); y = 0
    for i in g: m.paste(i, (0, y)); y += i.height
    m.save(f'../ohio/out/top/montage_{k//6}.jpg', quality=80); print(m.size)
