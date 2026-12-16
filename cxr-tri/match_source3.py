# -*- coding: utf-8 -*-
"""Class-restricted pHash match with correlation check (JPEG vs PNG tolerant)."""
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


def phash_u64(path, size=32, low=8):
    c = np.asarray(Image.open(path).convert("L").resize((size, size), Image.BILINEAR), dtype=np.float64)
    k = np.arange(size)
    basis = np.cos(np.pi * (2 * k[:, None] + 1) * k[None, :] / (2 * size))
    d = basis @ c @ basis.T
    lowf = d[:low, :low].flatten()
    bits = (lowf > np.median(lowf[1:])).astype(np.uint64)
    h = np.uint64(0)
    for b in bits:
        h = (h << np.uint64(1)) | b
    return h


def popcount(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


def small(path, n=64):
    a = np.asarray(Image.open(path).convert("L").resize((n, n), Image.BILINEAR), dtype=np.float32)
    return a / 255.0


def corr(a, b):
    a = a - a.mean(); b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d else 0.0


def main():
    import openpyxl
    url = {}
    for cls, d in ODO.items():
        wb = openpyxl.load_workbook(os.path.join(ORIG, f"{d}.metadata.xlsx"), read_only=True)
        for row in list(wb.active.iter_rows(values_only=True))[1:]:
            if row and row[0]:
                url[(cls, str(row[0]).strip().casefold())] = (row[3] or "").strip()
        wb.close()

    z = np.load(os.path.join(MAN, "orig_hashes.npz"), allow_pickle=True)
    names = list(z["names"]); hashes = z["hashes"]
    idx_by_cls = {}
    for i, nm in enumerate(names):
        idx_by_cls.setdefault(nm.split("/")[0], []).append(i)

    rows, unmatched, hams = [], [], []
    for cls in CLASSES:
        d = os.path.join(DATA, cls)
        cand = np.array(idx_by_cls[cls], dtype=int)
        H = hashes[cand]
        for fn in sorted(os.listdir(d)):
            if not fn.lower().endswith(".jpg"):
                continue
            lp = os.path.join(d, fn)
            h = phash_u64(lp)
            ham = popcount(H ^ h)
            order = np.argsort(ham)[:3]
            l64 = small(lp)
            best = None
            for oi in order:
                oname = names[cand[oi]]
                op = os.path.join(ORIG, ODO[cls], "images", oname.split("/")[1] + ".png")
                c = corr(l64, small(op))
                rec = (-c, int(ham[oi]), oname)
                if best is None or rec[0] < best[0]:
                    best = rec
            nc, hmin, oname = best
            c = -nc
            hams.append(hmin)
            if hmin <= 8 and c >= 0.80:
                rows.append({"local": f"{cls}/{fn}", "class": cls, "original": oname,
                             "hamming": hmin, "corr": round(c, 4),
                             "url": url.get((oname.split("/")[0], oname.split("/")[1].casefold()), "")})
            else:
                unmatched.append({"local": f"{cls}/{fn}", "class": cls, "best": oname,
                                  "hamming": hmin, "corr": round(c, 4)})

    print("matched", len(rows), "unmatched", len(unmatched))
    print("hamming hist", np.histogram(hams, bins=[0, 2, 4, 6, 8, 10, 14, 20, 33, 64])[0])
    for cls in CLASSES:
        m = sum(1 for r in rows if r["class"] == cls)
        u = sum(1 for r in unmatched if r["class"] == cls)
        print(f"  {cls}: {m}/{m+u} ({100*m/max(m+u,1):.1f}%)")

    with open(os.path.join(MAN, "orig_link.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["local", "class", "original", "hamming", "corr", "url"])
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(MAN, "unmatched.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["local", "class", "best", "hamming", "corr"])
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