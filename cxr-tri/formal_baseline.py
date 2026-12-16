# -*- coding: utf-8 -*-
"""P6 formal baseline on frozen_v2 (dev only; calib/test untouched).

Protocol (fixed before the run, no test-time tuning):
  5 folds x 3 repetitions on dev (2,431 images, cluster-aware splits from frozen_v2)
  fixed 10 epochs, AdamW 1e-4, cosine, label smoothing 0.05, no early stopping
  ImageNet normalization (mean [0.485,0.456,0.406], std [0.229,0.224,0.225])
  DenseNet121 ImageNet init, 160x160

Reported statistics are kept separate:
  - per-fold macro-AUC / macro-F1: mean +- std across folds (descriptive)
  - pooled OOF macro-AUC / macro-F1: point estimate + cluster bootstrap 95% CI
    (clusters = frozen_v2 duplicate-binding clusters; 2,000 resamples)

Outputs -> cxr-tri/experiments/p6_formal/
  oof_formal.csv, per_rep.json, folds.json, summary.json, config.json
  weights/formal_r{rep}_f{fold}.pt
"""
import csv
import hashlib
import json
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import densenet121

from cxr_config import WS
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2")
OUT = os.path.join(WS, "cxr-tri", "experiments", "p6_formal")
W = os.path.join(OUT, "weights")
os.makedirs(W, exist_ok=True)

SIZE = 160
EPOCHS = int(os.environ.get("CXR_EPOCHS", 10))
BS = 64
LR = 1e-4
WD = 1e-4
SMOOTH = 0.05
SEED = 2026
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
NREP = int(os.environ.get("CXR_REPS", 3))
NFOLD = int(os.environ.get("CXR_FOLDS", 5))
CLASSES = ["Normal", "Lung_Opacity", "Viral Pneumonia"]


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_rows():
    rows = []
    with open(os.path.join(MAN, "dev_folds_v2.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def build_arrays(rows):
    n = len(rows)
    X = np.zeros((n, SIZE, SIZE, 3), dtype=np.uint8)
    y = np.zeros(n, dtype=np.int64)
    for i, r in enumerate(rows):
        img = Image.open(r["path"]).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        X[i] = np.asarray(img)
        y[i] = int(r["label"])
    return X, y


def to_tensor(imgs_u8):
    """uint8 NHWC -> normalized float32 NCHW (ImageNet stats, the weights' native input)."""
    x = imgs_u8.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


def _auc_bin(y, p):
    y = np.asarray(y); p = np.asarray(p)
    pos = y == 1
    n_pos = int(pos.sum()); n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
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
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def macro_auc(y, p):
    return float(np.mean([_auc_bin((y == c).astype(int), p[:, c]) for c in range(p.shape[1])]))


def macro_f1(y, pred):
    f1s = []
    for c in range(3):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s))


def cluster_boot(y, p, clusters, n=2000, seed=0):
    """Resample CLUSTERS with replacement (duplicate-bound groups move together)."""
    rng = np.random.RandomState(seed)
    uniq = np.unique(clusters)
    members = {c: np.where(clusters == c)[0] for c in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([members[c] for c in pick])
        if len(np.unique(y[idx])) < 3:
            continue
        vals.append(macro_auc(y[idx], p[idx]))
    vals = np.array(vals)
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def train_one(X, y, tr, va, device, seed):
    seed_all(seed)
    model = densenet121(weights="DEFAULT")
    model.classifier = nn.Linear(model.classifier.in_features, 3)
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
    rng = np.random.RandomState(seed + 7)
    for ep in range(EPOCHS):
        model.train()
        order = rng.permutation(len(tr))
        for s in range(0, len(order), BS):
            b = tr[order[s:s + BS]]
            imgs = X[b].copy()
            flip = rng.random(len(b)) < 0.5
            if flip.any():
                imgs[flip] = imgs[flip][:, :, ::-1]
            k = rng.uniform(0.88, 1.12, size=(len(b), 1, 1, 1)).astype(np.float32)
            imgs = np.clip(imgs.astype(np.float32) * k, 0, 255).astype(np.uint8)
            xb = to_tensor(imgs).to(device)
            yb = torch.from_numpy(y[b]).long().to(device)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb, label_smoothing=SMOOTH)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    probs = []
    with torch.no_grad():
        for s in range(0, len(va), BS):
            b = va[s:s + BS]
            xb = to_tensor(X[b]).to(device)
            probs.append(F.softmax(model(xb), dim=1).cpu().numpy())
    return np.concatenate(probs), model


def main():
    t0 = time.time()
    rows = load_rows()
    X, y = build_arrays(rows)
    clusters = np.array([int(r["cluster"]) for r in rows])
    print(f"dev n={len(rows)} classes={np.bincount(y).tolist()} clusters={len(np.unique(clusters))}", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    code_sha = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
    config = {
        "script_sha256": code_sha, "split": "frozen_v2 dev", "n": len(rows),
        "classes": CLASSES, "rep": NREP, "folds": NFOLD, "epochs": EPOCHS,
        "batch": BS, "lr": LR, "wd": WD, "label_smoothing": SMOOTH,
        "size": SIZE, "normalize": "imagenet", "mean": MEAN.tolist(), "std": STD.tolist(),
        "seed_base": SEED, "early_stopping": False, "torch": torch.__version__,
        "cuda": torch.version.cuda, "device": str(device),
        "calib_test": "untouched",
    }
    json.dump(config, open(os.path.join(OUT, "config.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    oof_rows = []
    rep_metrics = []
    for rep in range(NREP):
        col = f"rep{rep}"
        folds = np.array([int(r[col]) for r in rows])
        oof = np.zeros((len(y), 3), dtype=np.float32)
        fold_metrics = []
        for k in range(NFOLD):
            tr = np.where(folds != k)[0]
            va = np.where(folds == k)[0]
            p, model = train_one(X, y, tr, va, device, SEED + 1000 * rep + k)
            oof[va] = p
            fold_metrics.append({
                "rep": rep, "fold": k,
                "macro_auc": round(macro_auc(y[va], p), 4),
                "macro_f1": round(macro_f1(y[va], p.argmax(1)), 4),
            })
            torch.save(model.state_dict(), os.path.join(W, f"formal_r{rep}_f{k}.pt"))
            print(f"rep{rep} fold{k} auc={fold_metrics[-1]['macro_auc']} "
                  f"f1={fold_metrics[-1]['macro_f1']} ({time.time()-t0:.0f}s)", flush=True)
            del model
            torch.cuda.empty_cache()
        pooled_auc = round(macro_auc(y, oof), 6)
        pooled_f1 = round(macro_f1(y, oof.argmax(1)), 6)
        m = {
            "rep": rep,
            "fold_macro_auc_mean": round(float(np.mean([f["macro_auc"] for f in fold_metrics])), 4),
            "fold_macro_auc_std": round(float(np.std([f["macro_auc"] for f in fold_metrics])), 4),
            "pooled_oof_macro_auc": pooled_auc,
            "pooled_oof_macro_f1": pooled_f1,
            "pooled_oof_ci95_cluster": cluster_boot(y, oof, clusters, seed=11 + rep),
            "folds": fold_metrics,
        }
        rep_metrics.append(m)
        print(f"rep{rep} pooled auc={pooled_auc} ci={m['pooled_oof_ci95_cluster']}", flush=True)
        for i, r in enumerate(rows):
            oof_rows.append({
                "path": r["path"], "class": r["class"], "cluster": r["cluster"],
                "rep": rep, "fold": folds[i], "y": int(y[i]),
                "p0": round(float(oof[i, 0]), 6), "p1": round(float(oof[i, 1]), 6),
                "p2": round(float(oof[i, 2]), 6),
            })

    with open(os.path.join(OUT, "oof_formal.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "cluster", "rep", "fold", "y", "p0", "p1", "p2"])
        w.writeheader()
        w.writerows(oof_rows)

    summary = {
        "config": config,
        "per_rep": rep_metrics,
        "rep_mean": {
            "fold_macro_auc_mean": round(float(np.mean([m["fold_macro_auc_mean"] for m in rep_metrics])), 4),
            "fold_macro_auc_std": round(float(np.mean([m["fold_macro_auc_std"] for m in rep_metrics])), 4),
            "pooled_macro_auc_mean": round(float(np.mean([m["pooled_oof_macro_auc"] for m in rep_metrics])), 6),
            "pooled_macro_auc_range": [min(m["pooled_oof_macro_auc"] for m in rep_metrics),
                                       max(m["pooled_oof_macro_auc"] for m in rep_metrics)],
            "pooled_macro_f1_mean": round(float(np.mean([m["pooled_oof_macro_f1"] for m in rep_metrics])), 4),
        },
        "elapsed_sec": round(time.time() - t0, 1),
    }
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(summary["rep_mean"], ensure_ascii=False))
    print("DONE")


if __name__ == "__main__":
    main()
