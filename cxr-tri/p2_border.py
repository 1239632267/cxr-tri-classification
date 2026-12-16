# -*- coding: utf-8 -*-
"""P2: border-ring shortcut classifier.

Question: can class be predicted from the outer 20 px ring alone?
If macro-AUC is well above chance (~0.5 for OvR macro-AUC), class is
entangled with image source / border artifacts, and any model trained on
full images may be reading provenance rather than lung pathology.

Feature: outer 20 px ring, mean-pooled on a 32x32 grid (interior = 0).
Model:   multinomial logistic regression (numpy), 5-fold CV over dev.
"""
import csv
import json
import sys
import time

import numpy as np
from PIL import Image

from cxr_config import WS
MAN = WS + r"\cxr-tri\manifests"
RING = 20
GRID = 32
SZ = 299
CLASSES = ["Normal", "Lung_Opacity", "Viral Pneumonia"]


def load_rows():
    rows = []
    with open(MAN + r"\dev_folds.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["rep"] == "0":
                rows.append(r)
    return rows


def featurize(path):
    im = Image.open(path).convert("L")
    if im.size != (SZ, SZ):
        im = im.resize((SZ, SZ))
    a = np.asarray(im, dtype=np.float32)
    yy, xx = np.mgrid[0:SZ, 0:SZ]
    mask = (yy < RING) | (yy >= SZ - RING) | (xx < RING) | (xx >= SZ - RING)
    v = a[mask]
    by = (yy[mask] * GRID) // SZ
    bx = (xx[mask] * GRID) // SZ
    flat = by * GRID + bx
    cnt = np.bincount(flat, minlength=GRID * GRID).astype(np.float32)
    s = np.bincount(flat, weights=v, minlength=GRID * GRID).astype(np.float32)
    feat = np.divide(s, cnt, out=np.zeros_like(s), where=cnt > 0)
    return feat


def auc_ovr(y, p, k):
    """macro one-vs-rest AUC, rank based (ties handled by average rank)."""
    aucs = []
    for c in range(k):
        pos = y == c
        npos, nneg = pos.sum(), (~pos).sum()
        if npos == 0 or nneg == 0:
            continue
        order = np.argsort(p[:, c], kind="mergesort")
        ranks = np.empty(len(p), dtype=np.float64)
        ranks[order] = np.arange(1, len(p) + 1)
        # average ties
        s = p[order, c]
        i = 0
        while i < len(s):
            j = i
            while j + 1 < len(s) and s[j + 1] == s[i]:
                j += 1
            if j > i:
                ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
            i = j + 1
        auc = (ranks[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)
        aucs.append(auc)
    return float(np.mean(aucs))


def train_logreg(X, y, k, iters=400, lr=0.35, l2=1e-3):
    n, d = X.shape
    W = np.zeros((d, k), dtype=np.float64)
    b = np.zeros(k, dtype=np.float64)
    Y = np.zeros((n, k))
    Y[np.arange(n), y] = 1.0
    for _ in range(iters):
        z = X @ W + b
        z -= z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        g = (p - Y) / n
        W -= lr * (X.T @ g + l2 * W)
        b -= lr * g.sum(axis=0)
    return W, b


def predict(X, W, b):
    z = X @ W + b
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def main():
    t0 = time.time()
    rows = load_rows()
    print(f"dev rows: {len(rows)}", flush=True)
    X = np.zeros((len(rows), GRID * GRID), dtype=np.float32)
    labs = np.zeros(len(rows), dtype=np.int64)
    for i, r in enumerate(rows):
        X[i] = featurize(r["path"])
        labs[i] = int(r["label"])
        if (i + 1) % 400 == 0:
            print(f"  features {i+1}/{len(rows)}  {time.time()-t0:.0f}s", flush=True)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd

    idx_by_key = {}
    for i, r in enumerate(rows):
        idx_by_key.setdefault((r["rep"], r["fold"]), []).append(i)
    aucs, accs = [], []
    for kk in sorted(idx_by_key):
        te = np.array(idx_by_key[kk])
        tr = np.setdiff1d(np.arange(len(rows)), te)
        W, b = train_logreg(Xn[tr], labs[tr], len(CLASSES))
        p = predict(Xn[te], W, b)
        aucs.append(auc_ovr(labs[te], p, len(CLASSES)))
        accs.append(float((p.argmax(1) == labs[te]).mean()))
        print(f"fold {kk}: macro-AUC={aucs[-1]:.3f} acc={accs[-1]:.3f}", flush=True)

    out = {
        "n": len(rows),
        "ring_px": RING,
        "grid": GRID,
        "macro_auc_mean": float(np.mean(aucs)),
        "macro_auc_std": float(np.std(aucs)),
        "acc_mean": float(np.mean(accs)),
        "acc_std": float(np.std(accs)),
        "chance_auc_ovr": 0.5,
        "chance_acc": 1.0 / len(CLASSES),
        "per_fold_auc": [round(a, 4) for a in aucs],
        "verdict": ("border carries class signal (AUC>0.60: add ROI crop / occlusion test)"
                    if np.mean(aucs) > 0.60 else
                    "border signal weak (AUC<=0.60: keep full-image models)"),
        "seconds": round(time.time() - t0, 1),
    }
    with open(MAN + r"\p2_border_report.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()