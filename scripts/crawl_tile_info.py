"""Ask INEGI's portal for the product list of every 1:10,000 tile (5 m terrain). Resumable; one JSON line per tile."""
import sys, json, os, time, urllib.request, urllib.parse
from concurrent.futures import ThreadPoolExecutor
import shapefile

shp, out = sys.argv[1], sys.argv[2]
URL = "https://www.inegi.org.mx/app/geo2/elevacionesmex/getF10KDescarga.do"
keys = [rec["cve_carta"] for rec in shapefile.Reader(shp, encoding="utf-8", encodingErrors="replace").iterRecords()]
done = set()
if os.path.exists(out):
    with open(out, encoding="utf-8") as f:
        done = {json.loads(l)["cve"] for l in f if l.strip()}
todo = [k for k in keys if k not in done]
print(len(keys), "tiles,", len(todo), "to fetch", flush=True)

def fetch(k):
    data = urllib.parse.urlencode({"res": "5", "mod": "T", "cve": k}).encode()
    for attempt in range(4):
        try:
            req = urllib.request.Request(URL, data=data, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return {"cve": k, "items": json.loads(r.read().decode("utf-8"))}
        except Exception as e:
            err = str(e); time.sleep(2 * (attempt + 1))
    return {"cve": k, "error": err}

n = 0
with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(6) as ex:
    for res in ex.map(fetch, todo):
        if "error" not in res:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
        n += 1
        if n % 1000 == 0:
            f.flush(); print(n, flush=True)
print("finished", n, flush=True)
