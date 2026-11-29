import csv, glob, sys
rows = []
for f in glob.glob('../ohio/scan/*.csv'):
    rows += list(csv.DictReader(open(f)))
F = lambda r, k: float(r[k] or 0)
print(len(rows), 'rings')
keep = [r for r in rows if F(r,'developed') < 0.10 and F(r,'water') < 0.15
        and F(r,'dev_open') < 0.4 and F(r,'edge_m') > F(r,'radius_m') + 30]
print(len(keep), 'after land-cover and edge filter')
import collections
per = collections.Counter(r['tile'] for r in keep)
# down-weight tiles that are full of rings (noisy terrain)
for r in keep:
    r['adj'] = F(r,'score') * F(r,'complete') / (1 + per[r['tile']] / 15)
keep.sort(key=lambda r: -r['adj'])
w = csv.DictWriter(open('../ohio/out/ranked.csv','w',newline=''), fieldnames=list(keep[0].keys()))
w.writeheader(); w.writerows(keep)
for i, r in enumerate(keep[:30]):
    print(i, r['tile'], r['lon'], r['lat'], 'R', r['radius_m'], 'sc', r['score'], 'c', r['complete'], 'g', r['gap'], 'sg', r['sign'], 'dev', r['developed'], r['dev_open'], 'adj %.1f' % r['adj'])
import statistics
print('radius quartiles', statistics.quantiles([F(r,'radius_m') for r in keep], n=4))
