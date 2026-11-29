import sys, io, os, zipfile, tempfile, glob, shutil, urllib.request, rasterio
out, key, url = sys.argv[1:4]
blob = urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=120).read()
tmp = tempfile.mkdtemp(prefix="inegi_")
with zipfile.ZipFile(io.BytesIO(blob)) as z:
    for n in z.namelist():
        p = os.path.normpath(os.path.join(tmp, n.replace("\\", "/")))
        if not p.startswith(tmp) or n.endswith(("/", "\\")): continue
        os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "wb").write(z.read(n))
hdr = glob.glob(os.path.join(tmp, "**", "hdr.adf"), recursive=True)[0]
with rasterio.open(hdr) as ds:
    prof = ds.profile; prof.update(driver="GTiff", compress="deflate", tiled=True, blockxsize=256, blockysize=256)
    with rasterio.open(os.path.join(out, key + ".tif"), "w", **prof) as dst: dst.write(ds.read())
shutil.rmtree(tmp, ignore_errors=True); print(key, "ok")
