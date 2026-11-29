"""Download lidar GRID terrain tiles inside a lon/lat box and convert each to a GeoTIFF. Resumable."""
import sys, json, csv, os, io, time, zipfile, tempfile, shutil, glob, urllib.request
from concurrent.futures import ThreadPoolExecutor
import rasterio

x0, y0, x1, y1 = map(float, sys.argv[1:5]); outdir = sys.argv[5]
os.makedirs(outdir, exist_ok=True)
src = {r["tile"]: r for r in csv.DictReader(open("out/tile_sources.csv", encoding="utf-8"))}
jobs = []
for l in open("data/inegi_index/tile_info.jsonl", encoding="utf-8"):
    d = json.loads(l); r = src[d["cve"]]
    if r["source"] != "lidar" or not (x0 <= float(r["lon"]) <= x1 and y0 <= float(r["lat"]) <= y1): continue
    g = [i for i in d["items"] if "lidar" in i["titulo"].lower() and i["cve_soft"] == "20"]
    if g and not os.path.exists(os.path.join(outdir, d["cve"] + ".tif")):
        jobs.append((d["cve"], g[0]["url_descarga"] + "_gr.zip"))
print(len(jobs), "to download", flush=True)

def get(job):
    k, url = job
    for attempt in range(3):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r: blob = r.read()
            tmp = tempfile.mkdtemp(prefix="inegi_")
            try:
                with zipfile.ZipFile(io.BytesIO(blob)) as z:
                    for n in z.namelist():           # extract by hand: flatten separators, refuse path escapes
                        p = os.path.normpath(os.path.join(tmp, n.replace("\\", "/")))
                        if not p.startswith(tmp) or n.endswith(("/", "\\")): continue
                        os.makedirs(os.path.dirname(p), exist_ok=True)
                        with open(p, "wb") as f: f.write(z.read(n))
                hdr = [h for h in glob.glob(os.path.join(tmp, "**", "hdr.adf"), recursive=True)]
                with rasterio.open(hdr[0]) as ds:
                    prof = ds.profile; prof.update(driver="GTiff", compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256)
                    with rasterio.open(os.path.join(outdir, k + ".tif.part"), "w", **prof) as dst: dst.write(ds.read())
                os.replace(os.path.join(outdir, k + ".tif.part"), os.path.join(outdir, k + ".tif"))
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            return k, None
        except Exception as e:
            err = repr(e); time.sleep(3 * (attempt + 1))
    return k, err

fails = 0
with ThreadPoolExecutor(4) as ex:
    for n, (k, err) in enumerate(ex.map(get, jobs), 1):
        if err: fails += 1; print("FAIL", k, err, flush=True)
        if n % 50 == 0: print(n, flush=True)
print("finished; failures:", fails, flush=True)
