# -*- coding: utf-8 -*-
"""Background download of CUDA wheels (extract later, after CPU jobs finish).

  python dl_cuda.py            # torch + torchvision cu121 -> .tmp\\wheels-cu
"""
import os
import sys
import time
import urllib.request

from cxr_config import WS
DEST = WS + r"\.tmp\wheels-cu"
URLS = {
    "torch-2.5.1+cu121-cp312-cp312-win_amd64.whl":
        "https://download.pytorch.org/whl/cu121/torch-2.5.1%2Bcu121-cp312-cp312-win_amd64.whl",
    "torchvision-0.20.1+cu121-cp312-cp312-win_amd64.whl":
        "https://download.pytorch.org/whl/cu121/torchvision-0.20.1%2Bcu121-cp312-cp312-win_amd64.whl",
}


def main():
    os.makedirs(DEST, exist_ok=True)
    for name, url in URLS.items():
        dest = os.path.join(DEST, name)
        if os.path.exists(dest) and os.path.getsize(dest) > 1_000_000:
            print(f"[skip] {name}", flush=True)
            continue
        t0 = time.time()
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r, open(dest + ".part", "wb") as f:
            total = int(r.headers.get("Content-Length") or 0)
            done, last = 0, 0.0
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
                done += len(chunk)
                if time.time() - last > 15:
                    print(f"{name}: {done/1e6:.0f}/{total/1e6:.0f}MB "
                          f"{done/1e6/max(time.time()-t0,1e-9):.2f}MB/s", flush=True)
                    last = time.time()
        os.replace(dest + ".part", dest)
        print(f"[done] {name} {os.path.getsize(dest)/1e6:.0f}MB {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()