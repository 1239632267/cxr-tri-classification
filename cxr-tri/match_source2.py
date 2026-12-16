# -*- coding: utf-8 -*-
"""Class-restricted, two-stage match: pHash shortlist + 64x64 MSE confirmation.

Saves:
  cxr-tri/manifests/orig_hashes.npz   (names, hashes per class)
  cxr-tri/manifests/orig_link.csv     (local, class, original, hamming, mse, url)
  cxr-tri/manifests/source_table.csv
  cxr-tri/manifests/unmatched.csv
"""
import csv
import os

import numpy as np
from PIL import Image

from cxr_config import WS
from cxr_config import RAW as DATA
from cxr_config import ORIG
MAN = WS + r"\cxr-tri\manifests"
CLASSES = ["Normal", "Lung_Opacity", "Viral Pneumonia"]
ODO = {"Normal": "Normal", "Lung_Opacity": "Lung_Opacity", "Viral Pneumonia": "Viral Pneumonia"}


def phash_bits(path, size=32, low=8):
    im = Image.open(path).convert("L").resize((size, size), Image.BILINEAR)
    c = np.asarray(im, dtype=np.float64)
    k = np.arange(size)
    basis = np.cos(np.pi * (2 * k[:, None] + 1) * k[None, :] / (2 * size))
    d = basis @ c @ basis.T
    lowf = d[:low, :low].flatten()
    med = np.median(lowf[1:])
    return (lowf > med).astype(np.uint64)


def to_u64(bits):
    h = np.uint64(0)
    for b in bits.astype(np.uint64):
        h = (h << np.uint64(1)) | b
    return h


def popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


def small(path, n=64):
    return np.asarray(Image.open(path).convert("L").resize((n, n), Image.BILINEAR), dtype=np.float32)


def main():
    import openpyxl
    url = {}
    for cls, d in ODO.items():
        wb = openpyxl.load_workbook(os.path.join(ORIG, f"{d}.metadata.xlsx"), read_only=True)
        for row in list(wb.active.iter_rows(values_only=True))[1:]:
            if row and row[0]:
                url[(cls, str(row[0]).strip())] = (row[3] or "").strip()
        wb.close()

    cache = os.path.join(MAN, "orig_hashes.npz")
    if os.path.exists(cache):
        z = np.load(cache, allow_pickle=True)
        names = list(z["names"])
        hashes = z["hashes"]
        print("hashes loaded", len(names))
    else:
        names, hashes = [], []
        for cls, d in ODO.items():
            idir = os.path.join(ORIG, d, "images")
            for fn in sorted(os.listdir(idir)):
                if fn.lower().endswith(".png"):
                    names.append(f"{cls}/{fn[:-4]}")
                    hashes.append(to_u64(phash_bits(os.path.join(idir, fn))))
        hashes = np.array(hashes, dtype=np.uint64)
        np.savez(cache, names=np.array(names), hashes=hashes)
        print("hashed", len(names))

    idx_by_cls = {}
    for i, nm in enumerate(names):
        idx_by_cls.setdefault(nm.split("/")[0], []).append(i)

    rows, unmatched = [], []
    for cls in CLASSES:
        d = os.path.join(DATA, cls)
        cand = np.array(idx_by_cls[cls], dtype=int)
        H = hashes[cand]
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith(".jpg"):
                continue
            lp = os.path.join(d, fn)
            h = to_u64(phash_bits(lp))
            ham = popcount(H ^ h)
            order = np.argsort(ham)[:3]
            l64 = small(lp)
            best = None
            for oi in order:
                oname = names[cand[oi]]
                op = os.path.join(ORIG, ODO[cls], "images", oname.split("/")[1] + ".png")
                mse = float(((small(op) / 255.0 - l64 / 255.0) ** 2).mean())
                rec = (mse, int(ham[oi]), oname)
                if best is None or rec[0] < best[0]:
                    best = rec
            mse, hmin, oname = best
            if hmin <= 12 and mse < 0.004:
                rows.append({"local": f"{cls}/{fn}", "class": cls, "original": oname,
                             "hamming": hmin, "mse": round(mse, 6),
                             "url": url.get((oname.split("/")[0], oname.split("/")[1]), "")})
            else:
                unmatched.append({"local": f"{cls}/{fn}", "class": cls,
                                  "best": oname, "hamming": hmin, "mse": round(mse, 6)})

    print("matched", len(rows), "unmatched", len(unmatched))
    for cls in CLASSES:
        m = sum(1 for r in rows if r["class"] == cls)
        u = sum(1 for r in unmatched if r["class"] == cls)
        print(f"  {cls}: matched {m} / {m+u}")

    with open(os.path.join(MAN, "orig_link.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["local", "class", "original", "hamming", "mse", "url"])
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(MAN, "unmatched.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["local", "class", "best", "hamming", "mse"])
        w.writeheader(); w.writerows(unmatched)

    from collections import Counter
    tab = Counter()
    for r in rows:
        u = r["url"]
        if "sirm.org" in u:
            u = "sirm.org (Italy)"
        elif "rsna-pneumonia" in u:
            u = "RSNA Pneumonia Challenge"
        elif "chest-xray-pneumonia" in u:
            u = "Kaggle chest-xray-pneumonia"
        else:
            u = u or "(no url)"
        tab[(u, r["class"])] += 1
    with open(os.path.join(MAN, "source_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["source", "class", "n"])
        for (u, c), n in sorted(tab.items()):
            w.writerow([u, c, n])
    for (u, c), n in sorted(tab.items()):
        print(f"  {u:32s} {c:16s} {n}")


if __name__ == "__main__":
    main()