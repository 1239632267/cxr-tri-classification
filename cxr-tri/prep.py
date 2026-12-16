# -*- coding: utf-8 -*-
"""P1/P3: 清点、近重复体检、dev/calib/test 划分与 5 折 x 3 重复。

依赖 numpy + Pillow。输出到 cxr-tri/manifests/。
聚类：以精确重复（md5）为簇分组；pHash 仅用于"近重复风险体检"报告，
      不参与划分（32x32 背景相似会误并簇）。
"""
import os, io, json, hashlib, random
from collections import defaultdict
import numpy as np
from PIL import Image

from cxr_config import RAW as ROOT, WS
OUT = os.path.join(WS, "cxr-tri", "manifests")
CLASSES = ["Normal", "Lung_Opacity", "Viral Pneumonia"]
os.makedirs(OUT, exist_ok=True)


def dct_matrix(n=32):
    k = np.arange(n)
    D = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    D[:, 0] *= 1 / np.sqrt(2)
    return D


D32 = dct_matrix(32)


def phash_bits(img):
    g = img.convert("L").resize((32, 32), Image.BILINEAR)
    a = np.asarray(g, dtype=np.float64)
    coef = D32 @ a @ D32.T
    low = coef[:8, :8].flatten()
    med = np.median(low[1:])
    return (low > med).astype(np.uint8)


def bits_hex(bits):
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return "%016x" % v


def hamming(a, b):
    return int(np.count_nonzero(a != b))


def binpack(items, fracs):
    """按簇大小把簇分到 len(fracs) 个桶，使各桶图像数接近目标比例。"""
    total = sum(c["n"] for c in items)
    targets = [f * total for f in fracs]
    cur = [0.0] * len(fracs)
    out = defaultdict(list)
    for c in sorted(items, key=lambda x: -x["n"]):
        deficits = [targets[i] - cur[i] for i in range(len(fracs))]
        i = max(range(len(fracs)), key=lambda j: deficits[j])
        out[i].append(c)
        cur[i] += c["n"]
    return out


def main():
    rows = []
    for ci, c in enumerate(CLASSES):
        d = os.path.join(ROOT, c)
        for name in sorted(os.listdir(d)):
            if name.lower().endswith(".jpg"):
                rows.append({"path": os.path.join(d, name), "cls": c, "label": ci, "name": name})
    print("images", len(rows))

    md5 = {}
    for r in rows:
        with open(r["path"], "rb") as f:
            md5[r["path"]] = hashlib.md5(f.read()).hexdigest()

    by_md5 = defaultdict(list)
    for r in rows:
        by_md5[md5[r["path"]]].append(r["path"])

    ph = {}
    for r in rows:
        with Image.open(r["path"]) as im:
            ph[r["path"]] = phash_bits(im)

    # 近重复体检（不参与划分）
    paths = [r["path"] for r in rows]
    hist = defaultdict(int)
    cross = 0
    pairs = []
    for i in range(len(paths)):
        bi = ph[paths[i]]
        for j in range(i + 1, len(paths)):
            h = hamming(bi, ph[paths[j]])
            if h <= 8:
                hist[h] += 1
                pairs.append((paths[i], paths[j], h))
    # 统计 <=4 的连通簇规模
    parent = {p: p for p in paths}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, h in pairs:
        if h <= 4:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra
    cl4 = defaultdict(list)
    for p in paths:
        cl4[find(p)].append(p)
    sizes = sorted((len(v) for v in cl4.values()), reverse=True)
    lab = {r["path"]: r["label"] for r in rows}
    cross4 = sum(1 for v in cl4.values() if len({lab[p] for p in v}) > 1)

    # 簇 = md5 组
    clusters = []
    for digest, ps in by_md5.items():
        cls = rows[[r["path"] for r in rows].index(ps[0])]["cls"]
        clusters.append({"cid": digest[:10], "class": cls, "n": len(ps), "paths": ps})
    print("clusters(md5)", len(clusters), "exact extra", len(rows) - len(clusters))

    rng = random.Random(2026)

    def split_class(items, fracs):
        items = list(items)
        rng.shuffle(items)
        return binpack(items, fracs)

    dev, calib, test = [], [], []
    for cname in CLASSES:
        cs = [c for c in clusters if c["class"] == cname]
        bins = split_class(cs, [0.70, 0.15, 0.15])
        dev += bins[0]
        calib += bins[1]
        test += bins[2]

    def write_meta(fname, cl):
        with io.open(os.path.join(OUT, fname), "w", encoding="utf-8", newline="") as f:
            f.write("path,label,class,cluster\n")
            for c in cl:
                for p in c["paths"]:
                    f.write("%s,%d,%s,%s\n" % (p.replace("\\", "/"), CLASSES.index(c["class"]), c["class"], c["cid"]))

    write_meta("calib.csv", calib)
    write_meta("test_holdout.csv", test)

    # dev 5 折 x 3 重复
    with io.open(os.path.join(OUT, "dev_folds.csv"), "w", encoding="utf-8", newline="") as f:
        f.write("rep,fold,path,label,class,cluster\n")
        for rep in range(3):
            for cname in CLASSES:
                cs = [c for c in dev if c["class"] == cname]
                rng2 = random.Random(1000 + rep * 37 + CLASSES.index(cname))
                order = cs[:]
                rng2.shuffle(order)
                bins = binpack(order, [0.2] * 5)
                for fold in range(5):
                    for c in bins[fold]:
                        for p in c["paths"]:
                            f.write("%d,%d,%s,%d,%s,%s\n" % (rep, fold, p.replace("\\", "/"), CLASSES.index(cname), cname, c["cid"]))

    with io.open(os.path.join(OUT, "manifest.csv"), "w", encoding="utf-8", newline="") as f:
        f.write("path,label,class,name,md5,phash\n")
        for r in rows:
            f.write("%s,%d,%s,%s,%s,%s\n" % (r["path"].replace("\\", "/"), r["label"], r["cls"], r["name"], md5[r["path"]], bits_hex(ph[r["path"]])))

    def counts(cl):
        d = defaultdict(int)
        for c in cl:
            d[c["class"]] += c["n"]
        return dict(d)

    summary = {
        "total_images": len(rows),
        "clusters_by_md5": len(clusters),
        "splits": {
            "dev": counts(dev), "calib": counts(calib), "test": counts(test),
        },
        "phash_pairs_by_hamming": {str(k): v for k, v in sorted(hist.items())},
        "phash_clusters_hamming_le4": {"n_clusters": len(cl4), "max_size": sizes[0] if sizes else 0,
                                        "sizes_top10": sizes[:10], "cross_class": cross4},
        "note": "split grouping uses exact md5 clusters; phash clustering kept as risk report only",
    }
    with io.open(os.path.join(OUT, "split_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2)[:1600])


if __name__ == "__main__":
    main()
