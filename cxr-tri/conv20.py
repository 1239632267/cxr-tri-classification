# -*- coding: utf-8 -*-
"""Convergence check: same formal protocol but 20 epochs, rep0 only (5 folds).
Pure diagnostic - does not replace the reported 10-epoch baseline.
Output -> cxr-tri/experiments/robustness/conv20.json
"""
import csv
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import densenet121

from cxr_config import WS
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2", "dev_folds_v2.csv")
OUT = os.path.join(WS, "cxr-tri", "experiments", "robustness")
os.makedirs(OUT, exist_ok=True)

SIZE = 160
EPOCHS = 20
BS = 64
LR = 1e-4
WD = 1e-4
SEED = 2026
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def seed_all(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = list(csv.DictReader(open(MAN, newline="", encoding="utf-8")))
    n = len(rows)
    X = np.zeros((n, SIZE, SIZE, 3), dtype=np.uint8)
    y = np.zeros(n, dtype=np.int64)
    folds = np.zeros(n, dtype=np.int64)
    for i, r in enumerate(rows):
        X[i] = np.asarray(Image.open(r["path"]).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))
        y[i] = int(r["label"])
        folds[i] = int(r["rep0"])
    oof = np.zeros((n, 3), dtype=np.float32)
    per_fold = []
    for k in range(5):
        seed_all(SEED + k)
        tr = np.where(folds != k)[0]; va = np.where(folds == k)[0]
        model = densenet121(weights="DEFAULT")
        model.classifier = nn.Linear(model.classifier.in_features, 3)
        model = model.to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        rng = np.random.RandomState(SEED + 100 + k)
        for ep in range(EPOCHS):
            model.train()
            order = rng.permutation(len(tr))
            for s in range(0, len(order), BS):
                b = tr[order[s:s + BS]]
                imgs = X[b].copy()
                flip = rng.random(len(b)) < 0.5
                if flip.any():
                    imgs[flip] = imgs[flip][:, :, ::-1]
                kk = rng.uniform(0.88, 1.12, size=(len(b), 1, 1, 1)).astype(np.float32)
                imgs = np.clip(imgs.astype(np.float32) * kk, 0, 255).astype(np.uint8)
                xb = (imgs.astype(np.float32) / 255.0 - MEAN) / STD
                xb = torch.from_numpy(np.ascontiguousarray(xb.transpose(0, 3, 1, 2))).float().to(device)
                yb = torch.from_numpy(y[b]).long().to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
                loss.backward(); opt.step()
            sched.step()
        model.eval()
        probs = []
        with torch.no_grad():
            for s in range(0, len(va), BS):
                b = va[s:s + BS]
                xb = (X[b].astype(np.float32) / 255.0 - MEAN) / STD
                xb = torch.from_numpy(np.ascontiguousarray(xb.transpose(0, 3, 1, 2))).float().to(device)
                probs.append(F.softmax(model(xb), dim=1).cpu().numpy())
        p = np.concatenate(probs)
        oof[va] = p
        per_fold.append(round(macro_auc(y[va], p), 4))
        print("fold%d auc=%.4f" % (k, per_fold[-1]), flush=True)
        del model
        torch.cuda.empty_cache()
    res = {"epochs": EPOCHS, "n": n, "per_fold": per_fold,
           "fold_mean": round(float(np.mean(per_fold)), 4),
           "fold_std": round(float(np.std(per_fold)), 4),
           "oof_macro_auc": round(macro_auc(y, oof), 4),
           "reference_10ep": {"fold_mean": 0.9846, "oof_macro_auc": 0.9845},
           "note": "diagnostic only; 10-epoch baseline remains the reported result"}
    json.dump(res, open(os.path.join(OUT, "conv20.json"), "w", encoding="utf-8"), indent=2)
    print(json.dumps(res, ensure_ascii=False), flush=True)
    print("DONE")


if __name__ == "__main__":
    main()