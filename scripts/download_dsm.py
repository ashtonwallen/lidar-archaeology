"""Download the lidar surface model (GRID) for every terrain tile already in a folder. Resumable.
Usage: download_dsm.py dtm_folder dsm_folder"""
import sys, json, os, io, time, zipfile, tempfile, shutil, glob, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import rasterio

dtm, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
API = "https://www.inegi.org.mx/app/geo2/elevacionesmex/getF10KDescarga.do"
keys = [os.path.basename(p)[:-4] for p in glob.glob(os.path.join(dtm, "*.tif"))]
todo = [k for k in keys if not os.path.exists(os.path.join(out, k + ".tif"))]
print(len(todo), "to download", flush=True)

def http(url, data=None):
    req = urllib.request.Request(url, data=data, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=120) as r: return r.read()

def get(k):
    err = "no lidar surface GRID listed"
    for attempt in range(3):
        try:
            items = json.loads(http(API, urllib.parse.urlencode({"res": "5", "mod": "S", "cve": k}).encode()).decode("utf-8"))
            g = [i for i in items if "lidar" in i["titulo"].lower() and i["cve_soft"] == "20"]
            if not g: return k, err
            blob = http(g[0]["url_descarga"] + "_gr.zip")
            tmp = tempfile.mkdtemp(prefix="inegi_")
            try:
                with zipfile.ZipFile(io.BytesIO(blob)) as z:
                    for n in z.namelist():
                        p = os.path.normpath(os.path.join(tmp, n.replace("\\", "/")))
                        if not p.startswith(tmp) or n.endswith(("/", "\\")): continue
                        os.makedirs(os.path.dirname(p), exist_ok=True)
                        with open(p, "wb") as f: f.write(z.read(n))
                hdr = glob.glob(os.path.join(tmp, "**", "hdr.adf"), recursive=True)
                with rasterio.open(hdr[0]) as ds:
                    prof = ds.profile; prof.update(driver="GTiff", compress="deflate", predictor=3, tiled=True, blockxsize=256, blockysize=256)
                    with rasterio.open(os.path.join(out, k + ".tif.part"), "w", **prof) as dst: dst.write(ds.read())
                os.replace(os.path.join(out, k + ".tif.part"), os.path.join(out, k + ".tif"))
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            return k, None
        except Exception as e:
            err = repr(e); time.sleep(3 * (attempt + 1))
    return k, err

fails = 0
with ThreadPoolExecutor(4) as ex:
    for n, (k, err) in enumerate(ex.map(get, todo), 1):
        if err: fails += 1; print("FAIL", k, err, flush=True)
        if n % 100 == 0: print(n, flush=True)
print("finished; failures:", fails, flush=True)
