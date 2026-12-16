# -*- coding: utf-8 -*-
"""Low-margin link sensitivity: recompute four-arm OOF macro-AUC after excluding rows whose
original-library link was ambiguous with corr_margin < tau (tau = 0.01 and 0.05).
Only re-uses existing OOF predictions; no retraining, no test access.
"""
import csv
import json
import os

import numpy as np

from cxr_config import WS
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2")
RES = os.path.join(WS, "cxr-tri", "experiments", "frozen_v2_results_norm")
OUT = os.path.join(RES, "low_margin_sensitivity.json")


def auc_bin(y, p):
    pos = y == 1; n1 = int(pos.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    o = np.argsort(p); r = np.empty(len(p), dtype=np.float64)
    r[o] = np.arange(1, len(p) + 1); sp = p[o]; i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def macro_auc(y, P):
    return float(np.mean([auc_bin((y == c).astype(int), P[:, c]) for c in range(3)]))


def main():
    margins = {}
    for r in csv.DictReader(open(os.path.join(MAN, "link_audit_v2.csv"), newline="", encoding="utf-8")):
        m = r["corr_margin"].strip()
        margins[r["original"].lower()] = float(m) if m else 1.0

    path2orig = {}
    for r in csv.DictReader(open(os.path.join(MAN, "manifest_v2.csv"), newline="", encoding="utf-8")):
        path2orig[r["path"].replace("\\", "/").lower()] = r.get("orig", "").lower()

    dev_paths = []
    for r in csv.DictReader(open(os.path.join(MAN, "dev_folds_v2.csv"), newline="", encoding="utf-8")):
        if r["mask_available"] == "1":
            dev_paths.append(r["path"].replace("\\", "/").lower())

    out = {}
    for arm in ["full", "border", "lung", "maskonly"]:
        p = os.path.join(RES, "oof_%s.csv" % arm)
        if not os.path.exists(p):
            continue
        rows = list(csv.DictReader(open(p, newline="", encoding="utf-8")))
        y = np.array([int(r["y"]) for r in rows])
        P = np.array([[float(r["p0"]), float(r["p1"]), float(r["p2"])] for r in rows])
        m = np.array([margins.get(path2orig.get(dev_paths[int(r["row"])], ""), 1.0) for r in rows])
        entry = {"n": int(len(y)), "macro_auc_all": round(macro_auc(y, P), 4)}
        for tau in (0.01, 0.05):
            keep = m >= tau
            entry["n_margin_ge_%s" % tau] = int(keep.sum())
            entry["macro_auc_margin_ge_%s" % tau] = (round(macro_auc(y[keep], P[keep]), 4)
                                                     if keep.sum() > 10 else None)
        out[arm] = entry
        print(arm, entry, flush=True)
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=2)
    print("DONE")


if __name__ == "__main__":
    main()