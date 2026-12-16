# -*- coding: utf-8 -*-
"""Build frozen_v2: one-to-one source linkage, duplicate/near-dup binding, re-split.

Fixes addressed (audit 2026-12-09):
  1. one-to-many original links (2,952 links -> 2,661 originals; 210 originals multi-linked)
  2. pHash<=4 near-duplicate pairs crossing folds / splits (15 pairs)
  3. same-source duplicates must share a split (bind by canonical original)

Outputs -> cxr-tri/manifests/frozen_v2/
  manifest_v2.csv, dev_folds_v2.csv, calib_v2.csv, test_v2.csv,
  link_audit_v2.csv, split_summary_v2.json
"""
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np

from cxr_config import ORIG, WS
MAN = os.path.join(WS, "cxr-tri", "manifests")
OUT = os.path.join(MAN, "frozen_v2")
os.makedirs(OUT, exist_ok=True)

SEED = 42
TARGET = {"dev": 0.70, "calib": 0.15, "test": 0.15}


def hamming(a, b):
    return bin((int(a) ^ int(b)) & 0xFFFFFFFFFFFFFFFF).count("1")


def load_csv(name):
    with open(os.path.join(MAN, name), newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def main():
    man = load_csv("manifest.csv")
    links = load_csv("orig_link.csv")
    n = len(man)
    idx = {r["class"] + "/" + r["name"]: i for i, r in enumerate(man)}

    # normalize link rows
    norm = []
    for r in links:
        local = r["local"].replace("\\", "/")
        orig = r["original"].replace("\\", "/").lower()
        norm.append({
            "local": local,
            "class": r["class"],
            "orig": orig,
            "hamming": int(r["hamming"]),
            "corr": float(r["corr"]),
            "url": r.get("url", ""),
        })

    # ---- 1) one-to-many resolution -------------------------------------
    by_orig = defaultdict(list)
    for r in norm:
        by_orig[r["orig"]].append(r)

    status = {}          # local -> ok / dup_same_image / ambiguous_dropped
    canonical = {}       # local -> orig (kept only)
    audit_rows = []
    one_to_many_groups = 0
    ambiguous_groups = 0
    dropped = 0
    for orig, rows in by_orig.items():
        md5s = {man[idx[r["local"]]]["md5"] for r in rows}
        if len(rows) == 1:
            status[rows[0]["local"]] = "ok"
            canonical[rows[0]["local"]] = orig
            continue
        one_to_many_groups += 1
        if len(md5s) == 1:
            # same underlying image duplicated locally: bind, do not drop
            for r in rows:
                status[r["local"]] = "dup_same_image"
                canonical[r["local"]] = orig
            audit_rows.append((orig, len(rows), len(md5s), round(rows[0]["corr"], 4), "", "duplicate_images_bound"))
            continue
        # ambiguous: keep best correlation, drop the rest
        ambiguous_groups += 1
        ordered = sorted(rows, key=lambda r: (-r["corr"], r["hamming"]))
        best = ordered[0]
        margin = round(best["corr"] - ordered[1]["corr"], 4) if len(ordered) > 1 else ""
        status[best["local"]] = "ok"
        canonical[best["local"]] = orig
        for r in rows:
            if r is best:
                continue
            status[r["local"]] = "ambiguous_dropped"
            dropped += 1
        audit_rows.append((orig, len(rows), len(md5s), round(best["corr"], 4), margin, "ambiguous_kept_best"))
    print(f"[link] one-to-many groups={one_to_many_groups} ambiguous={ambiguous_groups} dropped={dropped}")

    # ---- 2) cross-class pHash<=4 quarantine ------------------------------
    ph = np.array([int(r["phash"], 16) for r in man], dtype=np.uint64)
    lab = np.array([int(r["label"]) for r in man])
    cross_class_pairs = []
    near_pairs = []
    for i in range(n):
        for j in range(i + 1, n):
            if hamming(int(ph[i]), int(ph[j])) <= 4:
                if lab[i] == lab[j]:
                    near_pairs.append((i, j))
                else:
                    cross_class_pairs.append((i, j))
    quarantine = set()
    for i, j in cross_class_pairs:
        quarantine.add(i)
        quarantine.add(j)
    print(f"[near-dup] same-class pairs={len(near_pairs)} cross-class pairs={len(cross_class_pairs)} quarantine={len(quarantine)}")

    # ---- 3) union clusters ----------------------------------------------
    uf = UF(n)
    md5_first = {}
    for i, r in enumerate(man):
        m = r["md5"]
        if m in md5_first:
            uf.union(md5_first[m], i)
        else:
            md5_first[m] = i
    for i, j in near_pairs:
        uf.union(i, j)
    orig_first = {}
    for local, orig in canonical.items():
        i = idx[local]
        if orig in orig_first:
            uf.union(orig_first[orig], i)
        else:
            orig_first[orig] = i

    # ---- 4) cluster table ----------------------------------------------
    clusters = defaultdict(list)
    for i in range(n):
        clusters[uf.find(i)].append(i)
    cl_rows = []
    for root, members in clusters.items():
        cls = defaultdict(int)
        for m in members:
            cls[man[m]["class"]] += 1
        cl_rows.append({
            "root": root,
            "members": members,
            "class": max(cls, key=cls.get),
            "size": len(members),
            "excluded": any(m in quarantine for m in members),
        })
    cl_rows = [c for c in cl_rows if not c["excluded"]]
    print(f"[clusters] kept={len(cl_rows)} members={sum(c['size'] for c in cl_rows)} excluded_rows={n - sum(c['size'] for c in cl_rows)}")

    # ---- 5) stratified split by cluster ---------------------------------
    rng = np.random.RandomState(SEED)
    split_of_root = {}
    for cls in ["Normal", "Lung_Opacity", "Viral Pneumonia"]:
        pool = [c for c in cl_rows if c["class"] == cls]
        rng.shuffle(pool)
        total = sum(c["size"] for c in pool)
        quota = {s: total * f for s, f in TARGET.items()}
        got = {s: 0 for s in TARGET}
        # big clusters first, each goes to the split with the largest remaining need
        for c in sorted(pool, key=lambda x: -x["size"]):
            need = {s: quota[s] - got[s] for s in TARGET}
            s = max(need, key=need.get)
            split_of_root[c["root"]] = s
            got[s] += c["size"]
    # ---- 6) dev folds (5 x 3) ------------------------------------------
    dev_clusters = [c for c in cl_rows if split_of_root[c["root"]] == "dev"]
    fold_of_root = {}
    for cls in ["Normal", "Lung_Opacity", "Viral Pneumonia"]:
        pool = [c for c in dev_clusters if c["class"] == cls]
        for rep in range(3):
            rng.shuffle(pool)
            for k, c in enumerate(pool):
                fold_of_root.setdefault(c["root"], {})[f"rep{rep}"] = k % 5

    # ---- 7) write rows --------------------------------------------------
    manifest_rows, dev_rows, calib_rows, test_rows = [], [], [], []
    stats = defaultdict(lambda: defaultdict(int))
    for i, r in enumerate(man):
        local = r["class"] + "/" + r["name"]
        st = status.get(local, "unlinked")
        if i in quarantine:
            st = "quarantined_cross_class_near_dup"
        root = uf.find(i)
        keep = i not in quarantine and root in split_of_root
        split = split_of_root.get(root, "excluded") if keep else "excluded"
        orig = canonical.get(local, "")
        row = {
            "path": r["path"],
            "label": r["label"],
            "class": r["class"],
            "name": r["name"],
            "md5": r["md5"],
            "phash": r["phash"],
            "cluster": root,
            "split": split,
            "source": orig.split("/")[0] if orig else "",
            "orig": orig,
            "link_status": st,
            "mask_available": "1" if (orig and os.path.exists(os.path.join(
                ORIG,
                {"Normal": "Normal", "Lung_Opacity": "Lung_Opacity", "Viral Pneumonia": "Viral Pneumonia"}[r["class"]],
                "masks", orig.split("/")[1].capitalize() + ".png"))) else "0",
        }
        manifest_rows.append(row)
        if split == "excluded":
            continue
        stats[split][r["class"]] += 1
        if split == "dev":
            d = dict(row)
            for rep in range(3):
                d[f"rep{rep}"] = fold_of_root[root][f"rep{rep}"]
            dev_rows.append(d)
        elif split == "calib":
            calib_rows.append(row)
        else:
            test_rows.append(row)

    fields = list(manifest_rows[0].keys())
    with open(os.path.join(OUT, "manifest_v2.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(manifest_rows)

    dev_fields = fields + ["rep0", "rep1", "rep2"]
    with open(os.path.join(OUT, "dev_folds_v2.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=dev_fields)
        w.writeheader()
        w.writerows(dev_rows)
    for name, rows in [("calib_v2.csv", calib_rows), ("test_v2.csv", test_rows)]:
        with open(os.path.join(OUT, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows)

    with open(os.path.join(OUT, "link_audit_v2.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["original", "n_links", "n_unique_md5", "best_corr", "corr_margin", "action"])
        w.writerows(audit_rows)

    # ---- 8) verification -------------------------------------------------
    def edge_violations(rows):
        by_path = {r["path"]: r for r in rows}
        viol = {"md5": 0, "orig": 0, "phash": 0}
        seen = defaultdict(set)
        for r in rows:
            if r["md5"]:
                seen["md5:" + r["md5"]].add(r["split"])
            if r["orig"]:
                seen["orig:" + r["orig"]].add(r["split"])
        for k, v in seen.items():
            if len(v) > 1:
                viol[k.split(":")[0]] += 1
        # phash edges
        arr = [(int(r["phash"], 16), r["split"]) for r in rows]
        for i in range(len(arr)):
            for j in range(i + 1, len(arr)):
                if hamming(arr[i][0], arr[j][0]) <= 4 and arr[i][1] != arr[j][1]:
                    viol["phash"] += 1
        return viol

    all_kept = [r for r in manifest_rows if r["split"] != "excluded"]
    viol = edge_violations(all_kept)
    print("[verify] cross-split violations:", dict(viol))

    summary = {
        "total_rows": n,
        "kept": len(all_kept),
        "excluded": n - len(all_kept),
        "excluded_reasons": {
            "unlinked_ambiguous": dropped,
            "cross_class_near_dup": len(quarantine),
        },
        "clusters": {
            "n": len(cl_rows),
            "n_dev": len(dev_clusters),
            "max_size": max(c["size"] for c in cl_rows),
        },
        "splits": {k: dict(v) for k, v in stats.items()},
        "cross_split_violations": viol,
        "seed": SEED,
        "note": "clusters bind md5 dup, same canonical original, pHash<=4 same-class pairs; cross-class pHash<=4 rows quarantined.",
    }
    with open(os.path.join(OUT, "split_summary_v2.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
