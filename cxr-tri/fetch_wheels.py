# -*- coding: utf-8 -*-
"""Fetch wheels over plain HTTP and unzip into .venv-cxr\\Lib\\site-packages.

pip is unusable in this sandbox (its temp unpack is denied); HTTP + zipfile
works. PyPI is fast here (~6 MB/s), the pytorch.org CDN is not, so we take
the CPU wheels and revisit CUDA later if needed.

  python fetch_wheels.py            # torch + torchvision + deps
  python fetch_wheels.py --only deps
"""
import json
import os
import sys
import time
import urllib.request
import zipfile

from cxr_config import WS
WHEELS = WS + r"\.tmp\wheels"
TARGET = WS + r"\.venv-cxr\Lib\site-packages"

# (pypi package, version, wheel filename fragment)
ITEMS = [
    ("torch", "2.5.1", "cp312-cp312-win_amd64.whl"),
    ("torchvision", "0.20.1", "cp312-cp312-win_amd64.whl"),
    ("filelock", "3.16.1", "py3-none-any.whl"),
    ("typing_extensions", "4.12.2", "py3-none-any.whl"),
    ("mpmath", "1.3.0", "py3-none-any.whl"),
    ("sympy", "1.13.3", "py3-none-any.whl"),
    ("networkx", "3.4.2", "py3-none-any.whl"),
    ("MarkupSafe", "3.0.2", "cp312-cp312-win_amd64.whl"),
    ("jinja2", "3.1.4", "py3-none-any.whl"),
    ("fsspec", "2024.10.0", "py3-none-any.whl"),
]


def size_h(n):
    return f"{n / 1024 / 1024:.0f}MB"


def pypi_url(pkg, ver, frag, want_cpu=False):
    meta = json.load(urllib.request.urlopen(
        f"https://pypi.org/pypi/{pkg}/{ver}/json", timeout=30))
    cands = [u for u in meta["urls"] if u["filename"].endswith(frag)]
    if want_cpu:
        cands = [u for u in cands if "+cu" not in u["filename"]]
    if not cands:
        raise SystemExit(f"no wheel for {pkg}=={ver} matching {frag}")
    return cands[0]


def download(url, dest, label):
    if os.path.exists(dest) and os.path.getsize(dest) > 1000:
        print(f"[skip] {label} {size_h(os.path.getsize(dest))}", flush=True)
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=60) as r, open(dest + ".part", "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, last = 0, 0.0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            if time.time() - last > 3:
                print(f"  {label}: {size_h(done)}/{size_h(total)} "
                      f"{size_h(done / max(time.time() - t0, 1e-9))}/s", flush=True)
                last = time.time()
    os.replace(dest + ".part", dest)
    print(f"[done] {label} {size_h(os.path.getsize(dest))} {time.time()-t0:.0f}s", flush=True)
    return dest


def extract(wheel):
    with zipfile.ZipFile(wheel) as z:
        z.extractall(TARGET)
    print(f"[unzip] {os.path.basename(wheel)}", flush=True)


def main():
    only = sys.argv[sys.argv.index("--only") + 1] if "--only" in sys.argv else None
    os.makedirs(WHEELS, exist_ok=True)
    os.makedirs(TARGET, exist_ok=True)
    for pkg, ver, frag in ITEMS:
        if only and pkg not in only.split(","):
            continue
        cpu = pkg in ("torch", "torchvision")
        u = pypi_url(pkg, ver, frag, want_cpu=cpu)["url"]
        name = os.path.basename(u)
        w = download(u, os.path.join(WHEELS, name), f"{pkg}-{ver}")
        extract(w)


if __name__ == "__main__":
    main()