# -*- coding: utf-8 -*-
"""P9: formal ensemble evaluation on dev OOF probabilities.

Per sample, exactly one fold model per repetition is held out (the fold containing it),
so the honest ensemble is the 3-repetition average of those held-out models.
"""
import csv
import json
import os
from collections import defaultdict

import numpy as np

from cxr_config import WS
SRC = os.path.join(WS, "cxr-tri", "experiments", "p6_formal", "oof_formal.csv")
OUT = os.path.join(WS, "cxr-tri", "experiments", "p9_ensemble")
os.makedirs(OUT, exist_ok=True)

rows = list(csv.DictReader(open(SRC, newline="", encoding="utf-8")))
by_rep = defaultdict(dict)          # rep -> path -> (y, probs)
for r in rows:
    by_rep[int(r["rep"])][r["path"]] = (int(r["y"]), np.array([float(r["p0"]), float(r["p1"]), float(r["p2"])]))

paths = sorted(by_rep[0].keys())
assert all(sorted(by_rep[k].keys()) == paths for k in by_rep), "reps not aligned"
y = np.array([by_rep[0][p][0] for p in paths])
clusters = defaultdict(list)
for i, r in enumerate(rows):
    if r["rep"] == "0":
        clusters[r["cluster"]].append(i)
clusters = [np.array(v) for v in clusters.values()]
print("n=%d clusters=%d" % (len(paths), len(clusters)))


def macro_auc(y, prob):
    aucs = []
    for c in range(3):
        pos = y == c
        if pos.sum() == 0 or (~pos).sum() == 0:
            aucs.append(np.nan); continue
        s = prob[:, c]
        order = np.argsort(s, kind="mergesort")
        ranks = np.empty(len(s), float)
        ranks[order] = np.arange(1, len(s) + 1)
        # average ranks for ties
        uniq, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
        for u in np.where(cnt > 1)[0]:
            idx = np.where(inv == u)[0]
            ranks[idx] = ranks[idx].mean()
        n1 = pos.sum(); n0 = (~pos).sum()
        aucs.append((ranks[pos].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.nanmean(aucs)), aucs


def macro_f1(y, pred):
    f1s = []
    for c in range(3):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        p = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(0.0 if p + rc == 0 else 2 * p * rc / (p + rc))
    return float(np.mean(f1s)), f1s


# single-model per rep
single = {}
per_rep_auc = []
for rep in sorted(by_rep):
    pr = np.stack([by_rep[rep][p][1] for p in paths])
    a, _ = macro_auc(y, pr)
    per_rep_auc.append(a)
    single[rep] = pr
print("per-rep AUC", [round(a, 4) for a in per_rep_auc])

# ensemble = mean of the 3 held-out probabilities
ens = np.mean(np.stack([single[r] for r in sorted(single)]), axis=0)
auc_ens, auc_pc = macro_auc(y, ens)
pred = ens.argmax(1)
f1_ens, f1_pc = macro_f1(y, pred)
recall = [float((pred[y == c] == c).mean()) for c in range(3)]
acc = float((pred == y).mean())

# single baseline = mean of per-rep pooled AUC, and per-sample mean prob
base = np.mean(np.stack([single[r] for r in sorted(single)]), axis=0)  # same as ens for probs
# use rep-0 probabilities as the "single model" reference for paired delta
single_ref = single[0]
auc_single, _ = macro_auc(y, single_ref)


def boot_auc(prob, y, idx_list):
    vals = []
    for _ in range(1000):
        idx = np.concatenate([idx_list[np.random.randint(len(idx_list))] for _ in range(len(idx_list))])
        a, _ = macro_auc(y[idx], prob[idx])
        vals.append(a)
    return vals


rng = np.random.default_rng(2026)
np.random.seed(2026)
be = np.array(boot_auc(ens, y, clusters))
bs = np.array(boot_auc(single_ref, y, clusters))
delta = be - bs

summary = {
    "n": len(paths),
    "n_clusters": len(clusters),
    "ensemble": {
        "macro_auc": round(auc_ens, 6),
        "macro_auc_ci95": [round(float(np.percentile(be, 2.5)), 4), round(float(np.percentile(be, 97.5)), 4)],
        "per_class_auc": [round(a, 4) for a in auc_pc],
        "macro_f1": round(f1_ens, 4),
        "accuracy": round(acc, 4),
        "per_class_recall": [round(r, 4) for r in recall],
        "confusion": [[int(((y == a) & (pred == b)).sum()) for b in range(3)] for a in range(3)],
    },
    "single_rep0": {"macro_auc": round(auc_single, 6)},
    "per_rep_auc": [round(a, 6) for a in per_rep_auc],
    "per_rep_mean_std": [round(float(np.mean(per_rep_auc)), 4), round(float(np.std(per_rep_auc)), 4)],
    "paired_delta_vs_rep0": {
        "delta": round(auc_ens - auc_single, 4),
        "ci95": [round(float(np.percentile(delta, 2.5)), 4), round(float(np.percentile(delta, 97.5)), 4)],
    },
    "note": "Ensemble of the 3 held-out fold models per sample (one per repetition); no test involvement.",
}
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print(json.dumps(summary, ensure_ascii=False, indent=2))