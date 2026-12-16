# -*- coding: utf-8 -*-
"""P5: linear probe on frozen ImageNet features (dev split, 5-fold CV)."""
import csv
import json
import time

import numpy as np
import torch
import torch.nn as nn
from torchvision.models import densenet121, resnet18

from cxr_config import WS
CACHE = WS + r"\cxr-tri\cache"
MAN = WS + r"\cxr-tri\manifests"
OUT = WS + r"\cxr-tri\p5_probe.json"
MEAN, STD = 0.485, 0.229


def load_dev():
    x = np.load(f"{CACHE}\\dev_x.npy").astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    x = np.stack([x, x, x], axis=1)
    y = np.load(f"{CACHE}\\dev_y.npy")
    return torch.from_numpy(x), torch.from_numpy(y)


def fold_ids():
    out = []
    with open(f"{MAN}\\dev_folds.csv", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["rep"] == "0":
                out.append(int(r["fold"]))
    return np.array(out)


def featurize(body, x, batch=64):
    body.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out.append(body(x[i:i + batch]).cpu())
    return torch.cat(out)


def make_body(name):
    if name == "resnet18":
        m = resnet18(weights="IMAGENET1K_V1")
        return nn.Sequential(*list(m.children())[:-1], nn.Flatten())
    m = densenet121(weights="IMAGENET1K_V1")
    return nn.Sequential(m.features, nn.ReLU(inplace=True),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten())


def macro_auc(s, y, k=3):
    aucs = []
    for c in range(k):
        pos = y == c
        npos, nneg = int(pos.sum()), int((~pos).sum())
        if not npos or not nneg:
            continue
        order = np.argsort(s[:, c], kind="mergesort")
        ranks = np.empty(len(s))
        ranks[order] = np.arange(1, len(s) + 1)
        sv = s[order, c]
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


def fit_eval(Xtr, ytr, Xte, yte, iters=300, lr=0.5, l2=1e-3):
    Xtr = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    Xte = np.hstack([Xte, np.ones((len(Xte), 1))])
    Y = np.eye(3)[ytr]
    W = np.zeros((Xtr.shape[1], 3))
    for _ in range(iters):
        z = Xtr @ W
        z -= z.max(1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(1, keepdims=True)
        Wr = W.copy()
        Wr[-1] = 0.0
        W -= lr * (Xtr.T @ (p - Y) / len(Xtr) + l2 * Wr)
    return macro_auc(Xte @ W, yte)


def main():
    t0 = time.time()
    x, y = load_dev()
    fid = fold_ids()
    assert len(fid) == len(y), (len(fid), len(y))
    results = {}
    for name in ("resnet18", "densenet121"):
        body = make_body(name)
        feats = featurize(body, x).numpy().astype(np.float64)
        print(f"[{name}] feats {feats.shape} {time.time()-t0:.0f}s", flush=True)
        aucs = []
        for f in range(5):
            tr, te = fid != f, fid == f
            mu, sd = feats[tr].mean(0), feats[tr].std(0) + 1e-6
            aucs.append(fit_eval((feats[tr] - mu) / sd, y.numpy()[tr],
                                 (feats[te] - mu) / sd, y.numpy()[te]))
        results[name] = {"macro_auc_mean": round(float(np.mean(aucs)), 4),
                         "per_fold": [round(a, 4) for a in aucs]}
        print(f"[{name}] 5-fold macro-AUC {np.mean(aucs):.3f}", flush=True)
        del body, feats
    results["chance_auc_ovr"] = 0.5
    results["seconds"] = round(time.time() - t0, 1)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()