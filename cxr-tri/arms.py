# -*- coding: utf-8 -*-
"""Four-arm source/shortcut probe with one fixed, simple baseline.

Arms (same DenseNet121, same folds, only input changes):
  full    full 224 image
  border  outer ring only, center blacked out (border text / collimation)
  inner   center only, border blacked out (lung-field-ish, no lung mask)

Reports per arm: macro-AUC + bootstrap CI, macro-F1, per-class recall,
confusion matrix, per-fold numbers.

  python arms.py --arm border --folds 0,1,2,3,4 --epochs 3
"""
import argparse
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import densenet121

from cxr_config import WS
CACHE = WS + r"\cxr-tri\cache"
MAN = WS + r"\cxr-tri\manifests"
OUTDIR = WS + r"\cxr-tri\experiments"
CLASSES = ["Normal", "Lung_Opacity", "Viral Pneumonia"]


def folds_map():
    out = []
    with open(f"{MAN}\\dev_folds.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["rep"] == "0":
                out.append(int(r["fold"]))
    return np.array(out)


def macro_auc(scores, y, k=3):
    aucs = []
    for c in range(k):
        pos = y == c
        npos, nneg = int(pos.sum()), int((~pos).sum())
        if not npos or not nneg:
            continue
        order = np.argsort(scores[:, c], kind="mergesort")
        ranks = np.empty(len(scores))
        ranks[order] = np.arange(1, len(scores) + 1)
        sv = scores[order, c]
        i = 0
        while i < len(sv):
            j = i
            while j + 1 < len(sv) and sv[j + 1] == sv[i]:
                j += 1
            if j > i:
                ranks[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
            i = j + 1
        aucs.append((ranks[pos].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))
    return float(np.mean(aucs))


def macro_f1(y, pred, k=3):
    f1s = []
    for c in range(k):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s))


def confmat(y, pred, k=3):
    m = np.zeros((k, k), dtype=int)
    for t, p in zip(y, pred):
        m[int(t), int(p)] += 1
    return m.tolist()


def bootstrap_auc(scores, y, n=500, seed=0):
    rng = np.random.RandomState(seed)
    vals = []
    idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        vals.append(macro_auc(scores[b], y[b]))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def apply_arm(x, arm):
    if arm == "full":
        return x
    h = x.shape[-1]
    ring = max(8, int(round(h * 20 / 299)))  # 20 px at 299 -> scaled
    y = x.clone()
    if arm == "border":
        y[..., ring:h - ring, ring:h - ring] = 0.0
    elif arm == "inner":
        y[..., :ring, :] = 0.0
        y[..., h - ring:, :] = 0.0
        y[..., :, :ring] = 0.0
        y[..., :, h - ring:] = 0.0
    else:
        raise SystemExit(arm)
    return y


def _prep(x_np, size):
    t = torch.from_numpy(x_np.astype(np.float32) / 255.0).unsqueeze(1)
    if t.shape[-1] != size:
        t = torch.nn.functional.interpolate(t, size=(size, size), mode="bilinear",
                                            align_corners=False, antialias=True)
    t = (t - 0.485) / 0.229
    return t.repeat(1, 3, 1, 1)


def load_split(size=160):
    x = np.load(f"{CACHE}\\dev_x.npy")
    y = np.load(f"{CACHE}\\dev_y.npy")
    return _prep(x, size), torch.from_numpy(y)


def load_lung(size=160):
    x = np.load(f"{CACHE}\\dev_lung_x.npy")
    idx = np.load(f"{CACHE}\\dev_lung_idx.npy")
    y = np.load(f"{CACHE}\\dev_y.npy")[idx]
    return _prep(x, size), torch.from_numpy(y), idx


def make_model():
    m = densenet121(weights="IMAGENET1K_V1")
    m.classifier = nn.Linear(m.classifier.in_features, 3)
    return m


def run(arm, folds, epochs, lr=1e-4, batch=64, size=160):
    t0 = time.time()
    fid_all = folds_map()
    if arm == "lung":
        x, y, idx = load_lung(size)
        fid = fid_all[idx]
        x = apply_arm(x, "full")
    else:
        x, y = load_split(size)
        fid = fid_all
        x = apply_arm(x, arm)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    per_fold, all_scores, all_y = [], [], []
    for f in folds:
        tr, va = np.where(fid != f)[0], np.where(fid == f)[0]
        model = make_model().to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        dl = DataLoader(TensorDataset(x[tr], y[tr]), batch_size=batch, shuffle=True)
        for ep in range(epochs):
            model.train()
            for xb, yb in dl:
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad()
                loss = nn.functional.cross_entropy(model(xb), yb)
                loss.backward()
                opt.step()
            sched.step()
        model.eval()
        with torch.no_grad():
            logits = model(x[va].to(dev)).cpu()
        p = torch.softmax(logits, 1).numpy()
        yv = y[va].numpy()
        pred = p.argmax(1)
        auc = macro_auc(p, yv)
        f1 = macro_f1(yv, pred)
        rec = [float(((pred == c) & (yv == c)).sum() / max((yv == c).sum(), 1)) for c in range(3)]
        per_fold.append({"fold": int(f), "macro_auc": round(auc, 4),
                         "macro_f1": round(f1, 4),
                         "recall": [round(r, 4) for r in rec],
                         "confusion": confmat(yv, pred)})
        all_scores.append(p)
        all_y.append(yv)
        print(f"[{arm}] fold{f} auc {auc:.4f} f1 {f1:.4f} ({time.time()-t0:.0f}s)", flush=True)
    P = np.vstack(all_scores)
    Y = np.concatenate(all_y)
    lo, hi = bootstrap_auc(P, Y)
    res = {
        "arm": arm,
        "epochs": epochs,
        "size": size,
        "device": str(dev),
        "macro_auc_mean": round(float(np.mean([d["macro_auc"] for d in per_fold])), 4),
        "macro_auc_std": round(float(np.std([d["macro_auc"] for d in per_fold])), 4),
        "macro_auc_ci95": [round(lo, 4), round(hi, 4)],
        "macro_f1_mean": round(float(np.mean([d["macro_f1"] for d in per_fold])), 4),
        "pooled_confusion": confmat(Y, P.argmax(1)),
        "per_fold": per_fold,
        "seconds": round(time.time() - t0, 1),
    }
    os.makedirs(OUTDIR, exist_ok=True)
    with open(os.path.join(OUTDIR, f"arm_{arm}.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=2)
    print(json.dumps({k: res[k] for k in ("arm", "macro_auc_mean", "macro_auc_ci95",
                                          "macro_f1_mean")}, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["full", "border", "inner", "lung"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--size", type=int, default=160)
    a = ap.parse_args()
    run(a.arm, [int(v) for v in a.folds.split(",")], a.epochs, batch=a.batch, size=a.size)