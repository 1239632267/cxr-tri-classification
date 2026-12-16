# -*- coding: utf-8 -*-
"""P6: single-task DenseNet121 baseline.

Trains on dev folds (rep 0) with frozen-fold evaluation, reports macro-AUC.
Designed to be cheap: 160 px, batch 64, few epochs until a GPU is available.

  python p6_baseline.py --folds 0 --epochs 6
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
OUT = WS + r"\cxr-tri\p6_baseline.json"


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


def load_split(size=160):
    x = np.load(f"{CACHE}\\dev_x.npy")
    y = np.load(f"{CACHE}\\dev_y.npy")
    if x.shape[1] != size:
        step = x.shape[1] // size
        x = x[:, ::step, ::step][:, :size, :size]
    x = x.astype(np.float32) / 255.0
    x = (x - 0.485) / 0.229
    x = np.stack([x, x, x], axis=1)
    return torch.from_numpy(x), torch.from_numpy(y)


def make_model():
    m = densenet121(weights="IMAGENET1K_V1")
    m.classifier = nn.Linear(m.classifier.in_features, 3)
    return m


def run(folds, epochs, lr=1e-4, batch=64, size=160):
    t0 = time.time()
    x, y = load_split(size)
    fid = folds_map()
    res = {}
    for f in folds:
        tr = np.where(fid != f)[0]
        va = np.where(fid == f)[0]
        model = make_model()
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        lossf = nn.CrossEntropyLoss()
        ds = TensorDataset(x[tr], y[tr])
        dl = DataLoader(ds, batch_size=batch, shuffle=True, num_workers=0)
        best = -1.0
        for ep in range(1, epochs + 1):
            model.train()
            tot, n = 0.0, 0
            for xb, yb in dl:
                opt.zero_grad()
                out = model(xb)
                loss = lossf(out, yb)
                loss.backward()
                opt.step()
                tot += float(loss) * len(yb)
                n += len(yb)
            sched.step()
            model.eval()
            with torch.no_grad():
                logits = model(x[va])
            auc = macro_auc(torch.softmax(logits, 1).numpy(), y[va].numpy())
            best = max(best, auc)
            print(f"fold {f} ep {ep}: loss {tot/n:.4f} val macro-AUC {auc:.4f} "
                  f"({time.time()-t0:.0f}s)", flush=True)
        res[f"fold{f}"] = {"best_auc": round(best, 4),
                           "last_auc": round(auc, 4)}
    res["seconds"] = round(time.time() - t0, 1)
    res["size"] = size
    res["epochs"] = epochs
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", default="0")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--size", type=int, default=160)
    a = ap.parse_args()
    run([int(v) for v in a.folds.split(",")], a.epochs, a.lr, a.batch, a.size)