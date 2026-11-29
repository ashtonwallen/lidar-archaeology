import csv, statistics
rows = list(csv.DictReader(open('../ohio/out/ranked.csv')))
F = lambda r, k: float(r[k] or 0)
print('contrast quartiles', statistics.quantiles([F(r,'contrast') for r in rows], n=4))
for r in csv.DictReader(open('../ohio/out/scan_x32y437.csv')):
    if abs(F(r,'lat')-39.386)<0.006 and abs(F(r,'lon')+82.979)<0.008: print('hopeton', r)
k = [r for r in rows if 0.04 <= F(r,'contrast') <= 0.30 and F(r,'complete') >= 0.9 and F(r,'gap') <= 0.09
     and 18 <= F(r,'radius_m') <= 170 and F(r,'developed') < 0.03 and F(r,'dev_open') < 0.1 and F(r,'water') < 0.03 and r['sign']=='1']
k.sort(key=lambda r: -F(r,'score')*F(r,'complete'))
print(len(k))
w = csv.DictWriter(open('../ohio/out/ranked.csv','w',newline=''), fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(k)
for r in k[:12]: print(r['tile'], r['lon'], r['lat'], r['radius_m'], r['contrast'], r['complete'], r['score'])
