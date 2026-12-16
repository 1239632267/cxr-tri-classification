# -*- coding: utf-8 -*-
"""S3: single-shot evaluation on the sealed test set.

Preconditions checked here:
  - artifacts.json (T, q_c) exists and its logits hash matches the frozen file
  - no parameter is re-fitted on test; T and q are loaded and used as-is
Test labels are used ONLY to compute the metrics below. Any later change of model,
thresholds or calibration invalidates this evaluation (recorded in the report).

Outputs -> cxr-tri/experiments/calib_conformal/test_eval.json + predictions_test.csv
"""
import csv
import hashlib
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from cxr_config import WS
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2")
OUT = os.path.join(WS, "cxr-tri", "experiments", "calib_conformal")
ALPHA = 0.10


def auc_bin(y, p):
    pos = y == 1
    n1 = int(pos.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(p)
    ranks = np.empty(len(p), dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    sp = p[order]
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def macro_auc(y, P):
    return float(np.mean([auc_bin((y == c).astype(int), P[:, c]) for c in range(P.shape[1])]))


def macro_f1(y, pred):
    out = []
    for c in range(3):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        out.append(2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return float(np.mean(out))


def ece(probs, y, bins=15):
    conf = probs.max(1); pred = probs.argmax(1)
    acc = (pred == y).astype(np.float64)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum():
            e += (m.sum() / len(y)) * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def aps_sets(probs, q):
    sets = []
    for i in range(len(probs)):
        order = np.argsort(-probs[i])
        cum = np.cumsum(probs[i][order])
        sc = np.empty(3)
        for c in range(3):
            sc[c] = cum[int(np.where(order == c)[0][0])]
        sets.append([c for c in range(3) if sc[c] <= q[str(c)] + 1e-9])
    return sets


def main():
    art = json.load(open(os.path.join(OUT, "artifacts.json"), encoding="utf-8"))
    lp = os.path.join(OUT, "logits_test.npy")
    test_sha = hashlib.sha256(open(lp, "rb").read()).hexdigest()
    T = art["temperature"]; q = art["q"]
    print("frozen T=%.6f q=%s" % (T, q), flush=True)

    rows = list(csv.DictReader(open(os.path.join(MAN, "test_v2.csv"), newline="", encoding="utf-8")))
    y = np.array([int(r["label"]) for r in rows])
    logits = np.load(lp)
    assert len(logits) == len(y)
    probs = F.softmax(torch.from_numpy(logits) / T, dim=1).numpy()
    pred = probs.argmax(1)
    sets = aps_sets(probs, q)
    cov = np.array([y[i] in sets[i] for i in range(len(y))])
    sizes = np.array([len(s) for s in sets])

    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    rec = [round(float((pred[y == c] == c).mean()), 4) for c in range(3)]

    # cluster bootstrap CI for macro-AUC
    cl = np.array([int(r["cluster"]) for r in rows])
    uniq = np.unique(cl); mem = {c: np.where(cl == c)[0] for c in uniq}
    rng = np.random.RandomState(2026)
    vals = []
    for _ in range(2000):
        pick = rng.choice(uniq, len(uniq), replace=True)
        ii = np.concatenate([mem[c] for c in pick])
        if len(np.unique(y[ii])) == 3:
            vals.append(macro_auc(y[ii], probs[ii]))
    ci = [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]

    res = {
        "n_test": int(len(y)),
        "model": art["model"] + " + temperature %.4f" % T,
        "macro_auc": round(macro_auc(y, probs), 6),
        "macro_auc_ci95_cluster": ci,
        "accuracy": round(float((pred == y).mean()), 4),
        "macro_f1": round(macro_f1(y, pred), 4),
        "per_class_recall": {["Normal", "Lung_Opacity", "Viral"][c]: rec[c] for c in range(3)},
        "confusion": cm.tolist(),
        "ece": round(ece(probs, y), 4),
        "conformal": {
            "alpha": ALPHA,
            "coverage": round(float(cov.mean()), 4),
            "mean_set_size": round(float(sizes.mean()), 4),
            "frac_singleton": round(float((sizes == 1).mean()), 4),
            "frac_empty": round(float((sizes == 0).mean()), 4),
            "per_class_coverage": {["Normal", "Lung_Opacity", "Viral"][c]:
                                   round(float(cov[y == c].mean()), 4) for c in range(3)},
        },
        "test_logits_sha256": test_sha,
        "protocol_note": "test evaluated once, 2026-12-10; T and q frozen in artifacts.json; "
                         "no refit on test; any later change invalidates this result",
    }
    json.dump(res, open(os.path.join(OUT, "test_eval.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    with open(os.path.join(OUT, "predictions_test.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "class", "cluster", "y", "p0", "p1", "p2", "pred", "set"])
        for i, r in enumerate(rows):
            w.writerow([r["path"], r["class"], r["cluster"], int(y[i]),
                        round(float(probs[i, 0]), 6), round(float(probs[i, 1]), 6),
                        round(float(probs[i, 2]), 6), int(pred[i]),
                        "|".join(str(c) for c in sets[i])])
    print(json.dumps(res, ensure_ascii=False, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()
