# -*- coding: utf-8 -*-
"""Link local 299x299 JPEGs back to the original COVID-19 Radiography Database
files via perceptual hash, attach the per-file source URL from metadata.xlsx,
and copy lung masks for matched files.

Outputs under cxr-tri/manifests:
  orig_link.csv     local name, original name, class, hamming, url
  source_table.csv  source URL x class counts (local images)
"""
import csv
import os
import shutil

import numpy as np
from PIL import Image

from cxr_config import WS
from cxr_config import RAW as DATA
from cxr_config import ORIG
MAN = WS + r"\cxr-tri\manifests"
MASK = WS + r"\cxr-tri\masks"
CLASSES = ["Normal", "Lung_Opacity", "Viral Pneumonia"]
ORIG_DIR = {"Normal": "Normal", "Lung_Opacity": "Lung_Opacity",
            "Viral Pneumonia": "Viral Pneumonia"}


def phash(path, size=32, low=8):
    im = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float64)
    c = np.asarray(Image.fromarray(a.astype(np.uint8)), dtype=np.float64)
    # 2D DCT-II via matrix multiply
    n = size
    k = np.arange(n)
    basis = np.cos(np.pi * (2 * k[:, None] + 1) * k[None, :] / (2 * n))
    d = basis @ c @ basis.T
    lowf = d[:low, :low].flatten()
    med = np.median(lowf[1:])
    bits = (lowf > med).astype(np.uint64)
    h = np.uint64(0)
    for b in bits:
        h = (h << np.uint64(1)) | b
    return np.uint64(h)


def popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


def main():
    # metadata: original name -> url
    import openpyxl
    url = {}
    for cls, d in ORIG_DIR.items():
        f = os.path.join(ORIG, f"{d}.metadata.xlsx")
        wb = openpyxl.load_workbook(f, read_only=True)
        for row in list(wb.active.iter_rows(values_only=True))[1:]:
            if row and row[0]:
                url[(cls, str(row[0]).strip())] = (row[3] or "").strip()
        wb.close()
    print("metadata rows:", len(url))

    # originals: name -> hash
    orig = []
    for cls, d in ORIG_DIR.items():
        idir = os.path.join(ORIG, d, "images")
        for fn in sorted(os.listdir(idir)):
            if not fn.lower().endswith(".png"):
                continue
            name = fn[:-4]
            orig.append((cls, name, phash(os.path.join(idir, fn))))
    print("originals hashed:", len(orig))
    H = np.array([o[2] for o in orig], dtype=np.uint64)
    meta = [(o[0], o[1]) for o in orig]

    rows, unmatched = [], 0
    for cls in CLASSES:
        d = os.path.join(DATA, cls)
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith(".jpg"):
                continue
            h = phash(os.path.join(d, fn))
            ham = popcount(H ^ h)
            j = int(np.argmin(ham))
            if int(ham[j]) <= 6:
                ocls, oname = meta[j]
                rows.append({"local": f"{cls}/{fn}", "class": cls,
                             "original": f"{ocls}/{oname}",
                             "hamming": int(ham[j]),
                             "url": url.get((ocls, oname), "")})
            else:
                unmatched += 1
                rows.append({"local": f"{cls}/{fn}", "class": cls, "original": "",
                             "hamming": int(ham[j]), "url": ""})
    print("matched:", len(rows) - unmatched, "unmatched:", unmatched)

    os.makedirs(MAN, exist_ok=True)
    with open(os.path.join(MAN, "orig_link.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["local", "class", "original", "hamming", "url"])
        w.writeheader()
        w.writerows(rows)

    # source x class table
    from collections import Counter
    tab = Counter()
    for r in rows:
        u = r["url"] or "(unmatched)"
        if "sirm.org" in u:
            u = "sirm.org (Italy)"
        elif "rsna-pneumonia" in u:
            u = "RSNA Pneumonia Challenge"
        elif "paultimothymooney/chest-xray-pneumonia" in u:
            u = "Kaggle chest-xray-pneumonia"
        tab[(u, r["class"])] += 1
    with open(os.path.join(MAN, "source_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["source", "class", "n"])
        for (u, c), n in sorted(tab.items()):
            w.writerow([u, c, n])
    for (u, c), n in sorted(tab.items()):
        print(f"{u:34s} {c:16s} {n}")

    # copy masks for matched files
    os.makedirs(MASK, exist_ok=True)
    copied = 0
    for r in rows:
        if not r["original"]:
            continue
        ocls, oname = r["original"].split("/")
        src = os.path.join(ORIG, ORIG_DIR[ocls], "masks", oname + ".png")
        if not os.path.exists(src):
            continue
        dst_dir = os.path.join(MASK, r["class"])
        os.makedirs(dst_dir, exist_ok=True)
        shutil.copyfile(src, os.path.join(dst_dir, oname + ".png"))
        copied += 1
    print("masks copied:", copied)


if __name__ == "__main__":
    main()