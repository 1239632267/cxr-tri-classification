# -*- coding: utf-8 -*-
"""S4: does training with random lung-outside occlusion move the model onto lung content?

Same 1,898 mask-matched dev rows, same 5 folds (frozen_v2 rep0), same 10-epoch protocol
and ImageNet normalization as the formal baseline. Two arms only differ in training input:
  control : original image
  occl    : with p=0.5 per sample, pixels OUTSIDE the lung mask are zeroed

Both arms are then evaluated on three input variants (no retraining):
  original, lung_limited (outside zeroed), outside_only (lung zeroed).

Outputs -> cxr-tri/experiments/occl/{control,occl}.json, oof_*.csv, weights/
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
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2")
from cxr_config import ORIG
OUT = os.path.join(WS, "cxr-tri", "experiments", "occl")
W = os.path.join(OUT, "weights")
os.makedirs(W, exist_ok=True)

SIZE = 160
EPOCHS = 10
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


def mask_index():
    idx = {}
    for cls in ["Normal", "Lung_Opacity", "Viral Pneumonia"]:
        d = os.path.join(ORIG, cls, "masks")
        for fn in os.listdir(d):
            idx[(cls.lower(), os.path.splitext(fn)[0].lower())] = os.path.join(d, fn)
    return idx


def load_rows():
    idx = mask_index()
    rows = []
    for r in csv.DictReader(open(os.path.join(MAN, "dev_folds_v2.csv"), newline="", encoding="utf-8")):
        if r["mask_available"] != "1":
            continue
        ocls, obase = r["orig"].split("/")
        mp = idx.get((ocls.lower(), obase.lower()))
        if not mp:
            continue
        r["mask_path"] = mp
        rows.append(r)
    return rows


def load_arrays(rows):
    n = len(rows)
    X = np.zeros((n, SIZE, SIZE, 3), dtype=np.uint8)
    M = np.zeros((n, SIZE, SIZE), dtype=np.uint8)
    y = np.zeros(n, dtype=np.int64)
    for i, r in enumerate(rows):
        X[i] = np.asarray(Image.open(r["path"]).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))
        m = Image.open(r["mask_path"]).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
        M[i] = (np.asarray(m) > 127).astype(np.uint8)
        y[i] = int(r["label"])
    return X, M, y


def norm(imgs_u8):
    x = imgs_u8.astype(np.float32) / 255.0
    return (x - MEAN) / STD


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


def train_arm(name, X, M, y, folds, device):
    oof = np.zeros((len(y), 3), dtype=np.float32)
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
                if name == "occl":
                    drop = rng.random(len(b)) < 0.5
                    for j in np.where(drop)[0]:
                        imgs[j] = imgs[j] * M[b[j]][..., None]
                xb = torch.from_numpy(np.ascontiguousarray(norm(imgs).transpose(0, 3, 1, 2))).float().to(device)
                yb = torch.from_numpy(y[b]).long().to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb, label_smoothing=0.05)
                loss.backward()
                opt.step()
            sched.step()
        model.eval()
        probs = []
        with torch.no_grad():
            for s in range(0, len(va), BS):
                b = va[s:s + BS]
                xb = torch.from_numpy(np.ascontiguousarray(norm(X[b]).transpose(0, 3, 1, 2))).float().to(device)
                probs.append(F.softmax(model(xb), dim=1).cpu().numpy())
        p = np.concatenate(probs)
        oof[va] = p
        per_fold.append(round(macro_auc(y[va], p), 4))
        torch.save(model.state_dict(), os.path.join(W, "%s_fold%d.pt" % (name, k)))
        print("%s fold%d auc=%.4f" % (name, k, per_fold[-1]), flush=True)
        del model
        torch.cuda.empty_cache()
    res = {"arm": name, "n": int(len(y)), "epochs": EPOCHS,
           "macro_auc": round(macro_auc(y, oof), 4),
           "macro_f1": round(macro_f1(y, oof.argmax(1)), 4),
           "per_fold": per_fold}
    json.dump(res, open(os.path.join(OUT, name + ".json"), "w", encoding="utf-8"), indent=2)
    return res, oof


def eval_variants(name, X, M, y, folds, device):
    """Load the arm's fold models and evaluate on original / lung_limited / outside_only."""
    out = {}
    variants = {"original": lambda x, m: x,
                "lung_limited": lambda x, m: x * m[..., None],
                "outside_only": lambda x, m: x * (1 - m[..., None])}
    for vname, fn in variants.items():
        oof = np.zeros((len(y), 3), dtype=np.float32)
        for k in range(5):
            va = np.where(folds == k)[0]
            model = densenet121(weights=None)
            model.classifier = nn.Linear(model.classifier.in_features, 3)
            model.load_state_dict(torch.load(os.path.join(W, "%s_fold%d.pt" % (name, k)),
                                             map_location=device, weights_only=True))
            model.to(device).eval()
            imgs = np.stack([fn(X[i], M[i]) for i in va]).astype(np.uint8)
            probs = []
            with torch.no_grad():
                for s in range(0, len(va), BS):
                    xb = torch.from_numpy(np.ascontiguousarray(
                        norm(imgs[s:s + BS]).transpose(0, 3, 1, 2))).float().to(device)
                    probs.append(F.softmax(model(xb), dim=1).cpu().numpy())
            oof[va] = np.concatenate(probs)
            del model
            torch.cuda.empty_cache()
        out[vname] = {"macro_auc": round(macro_auc(y, oof), 4),
                      "macro_f1": round(macro_f1(y, oof.argmax(1)), 4)}
    return out


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_rows()
    X, M, y = load_arrays(rows)
    folds = np.array([int(r["rep0"]) for r in rows])
    print("n=%d class=%s folds=%s" % (len(rows), np.bincount(y).tolist(), np.bincount(folds).tolist()), flush=True)
    results = {}
    for arm in ["control", "occl"]:
        results[arm], _ = train_arm(arm, X, M, y, folds, device)
    for arm in ["control", "occl"]:
        results[arm]["eval_variants"] = eval_variants(arm, X, M, y, folds, device)
        print(arm, json.dumps(results[arm], ensure_ascii=False), flush=True)
    json.dump(results, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()