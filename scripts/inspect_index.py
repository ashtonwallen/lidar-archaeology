import sys, collections
import shapefile
for p in sys.argv[1:]:
    r = shapefile.Reader(p, encoding="utf-8", encodingErrors="replace")
    print(p, len(r), r.bbox)
    print([f[:3] for f in r.fields])
    recs = r.records()
    for rec in recs[:3]: print(list(rec))
    for i, f in enumerate(r.fields[1:]):
        c = collections.Counter(rec[i] for rec in recs)
        if len(c) <= 40: print(f[0], dict(c))
        else: print(f[0], len(c), "distinct e.g.", list(c)[:5])
