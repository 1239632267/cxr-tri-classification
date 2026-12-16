# -*- coding: utf-8 -*-
"""Build dev cache with real lung masks (matched originals only).

  scripts: cxr-tri/build_lung_cache.py
  input : manifests/dev_folds.csv (rep 0), manifests/orig_link.csv, cxr-tri/masks
  output: cache/dev_lung_x.npy  (uint8 299x299, masked images)
          cache/dev_lung_idx.npy (indices into dev order)
"""
import csv
import os

import numpy as np
from PIL import Image

from cxr_config import WS
MAN = WS + r"\cxr-tri\manifests"
CACHE = WS + r"\cxr-tri\cache"
MASK = WS + r"\cxr-tri\masks"
from cxr_config import ORIG
ODO = {"Normal": "Normal", "Lung_Opacity": "Lung_Opacity", "Viral Pneumonia": "Viral Pneumonia"}


def main():
    link = {}
    with open(os.path.join(MAN, "orig_link.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            link[r["local"]] = r["original"]

    rows = []
    with open(os.path.join(MAN, "dev_folds.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["rep"] == "0":
                rows.append(r)

    xs, idx = [], []
    missing = 0
    for i, r in enumerate(rows):
        cls = r["class"]
        fn = os.path.basename(r["path"].replace("\\", "/"))
        local = f"{cls}/{fn}"
        oname = link.get(local)
        if not oname:
            missing += 1
            continue
        ocls, obase = oname.split("/")
        mp = os.path.join(ORIG, ODO[ocls], "masks", obase + ".png")
        if not os.path.exists(mp):
            mp2 = os.path.join(MASK, cls, obase + ".png")
            mp = mp2 if os.path.exists(mp2) else None
        if not mp:
            missing += 1
            continue
        img = Image.open(r["path"].replace("\\", "/")).convert("L").resize((299, 299), Image.BILINEAR)
        m = Image.open(mp).convert("L").resize((299, 299), Image.BILINEAR)
        a = np.asarray(img, dtype=np.float32)
        mm = (np.asarray(m, dtype=np.float32) > 127).astype(np.float32)
        xs.append((a * mm).astype(np.uint8))
        idx.append(i)

    x = np.stack(xs)
    np.save(os.path.join(CACHE, "dev_lung_x.npy"), x)
    np.save(os.path.join(CACHE, "dev_lung_idx.npy"), np.array(idx, dtype=np.int64))
    print("saved", x.shape, "covered", len(idx), "of", len(rows), "missing mask", missing)


if __name__ == "__main__":
    main()