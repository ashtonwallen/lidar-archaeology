import csv
rows = list(csv.DictReader(open('../ohio/out/rings_pond.csv')))
F = lambda r, k: float(r[k] or 0)
pond = [r for r in rows if F(r,'level') < -0.15 or F(r,'flat') > 0.1]
k = [r for r in rows if abs(F(r,'level')) <= 0.15 and F(r,'flat') <= 0.02 and F(r,'in_slope') < 0.03
     and F(r,'contrast') <= 0.35 and F(r,'complete') >= 0.83 and 15 <= F(r,'radius_m') <= 190]
print(len(rows), 'measured,', len(pond), 'pond-like,', len(k), 'kept')
k.sort(key=lambda r: -F(r,'score') * F(r,'complete'))
w = csv.DictWriter(open('../ohio/out/ranked.csv','w',newline=''), fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(k)
for r in k[:12]: print(r['tile'][:10], r['radius_m'], r['contrast'], r['complete'], r['score'], r['sign'], r['level'], r['flat'])
