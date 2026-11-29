import sys, random, shapefile
r = shapefile.Reader(sys.argv[1], encoding="utf-8", encodingErrors="replace")
boxes = {"sinaloa_nayarit": (-106.6, 21.8, -105.0, 23.2), "huasteca": (-98.6, 21.4, -97.4, 22.6), "tabasco": (-93.5, 17.6, -92.5, 18.4)}
random.seed(1)
for n, (x0, y0, x1, y1) in boxes.items():
    ks = [sr.record["cve_carta"] for sr in r.iterShapeRecords() if x0 <= (sr.shape.bbox[0]+sr.shape.bbox[2])/2 <= x1 and y0 <= (sr.shape.bbox[1]+sr.shape.bbox[3])/2 <= y1]
    print(n, len(ks), " ".join(random.sample(ks, 3)))
