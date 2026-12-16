# -*- coding: utf-8 -*-
"""Same-sample four-arm comparison on frozen_v2 + occlusion eval of the full model.

All arms use the SAME rows (dev rows with a valid source mask), SAME folds (rep0),
SAME seeds / epochs / optimizer. Only the input pixels differ:
  full      : original image
  border    : 20px ring kept, centre zeroed
  lung      : official mask applied
  maskonly  : binary mask as input (shape-only control)

Additionally the full-arm weights are re-evaluated on three variants of the SAME
validation images (original / edge-zeroed / lung-limited) so that "what does the
trained model rely on" is answered by one model, not by re-training.

Outputs -> cxr-tri/experiments/frozen_v2_results/
  arm_{full,border,lung,maskonly}.json, occlusion.json, oof_{arm}.csv,
  weights/{arm}_fold{k}.pt, run_meta.json
"""
import csv
import json
import os
import random
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import densenet121

from cxr_config import WS
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2")
from cxr_config import ORIG
OUT = os.path.join(WS, "cxr-tri", "experiments", "frozen_v2_results_norm")
W = os.path.join(OUT, "weights")
os.makedirs(W, exist_ok=True)

SIZE = 160
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
EPOCHS = 3
BS = 64
LR = 1e-4
SEED = 2026
ARMS = ["full", "border", "lung", "maskonly"]
CLASSES = ["Normal", "Lung_Opacity", "Viral Pneumonia"]
OD = {"Normal": "Normal", "Lung_Opacity": "Lung_Opacity", "Viral Pneumonia": "Viral Pneumonia"}


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


MASK_INDEX = {}


def build_mask_index():
    if MASK_INDEX:
        return MASK_INDEX
    for cls in OD.values():
        d = os.path.join(ORIG, cls, "masks")
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            MASK_INDEX[(cls.lower(), os.path.splitext(fn)[0].lower())] = os.path.join(d, fn)
    return MASK_INDEX


def load_rows():
    idx = build_mask_index()
    rows = []
    with open(os.path.join(MAN, "dev_folds_v2.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["mask_available"] != "1":
                continue
            ocls, obase = r["orig"].split("/")
            mp = idx.get((ocls.lower(), obase.lower()))
            if not mp:
                continue
            r["mask_path"] = mp
            rows.append(r)
    return rows


def build_arrays(rows):
    n = len(rows)
    X = np.zeros((n, SIZE, SIZE, 3), dtype=np.uint8)
    M = np.zeros((n, SIZE, SIZE), dtype=np.uint8)
    y = np.zeros(n, dtype=np.int64)
    for i, r in enumerate(rows):
        img = Image.open(r["path"]).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        X[i] = np.asarray(img)
        m = Image.open(r["mask_path"]).convert("L").resize((SIZE, SIZE), Image.BILINEAR)
        M[i] = (np.asarray(m) > 127).astype(np.uint8)
        y[i] = int(r["label"])
    return X, M, y


def ring_mask():
    m = np.ones((SIZE, SIZE), dtype=bool)
    m[20:SIZE - 20, 20:SIZE - 20] = False
    return m


RING = ring_mask()


def apply_arm(x, m, arm):
    """x uint8 HxWx3, m uint8 HxW -> float32 CHW in [0,1]"""
    img = x.astype(np.float32) / 255.0
    if arm == "full":
        out = img
    elif arm == "border":
        out = img * RING[..., None]
    elif arm == "lung":
        out = img * m[..., None]
    elif arm == "maskonly":
        out = np.repeat(m[..., None].astype(np.float32), 3, axis=2)
    else:
        raise ValueError(arm)
    chw = out.transpose(2, 0, 1)
    chw = (chw - MEAN) / STD
    return np.ascontiguousarray(chw.astype(np.float32))


def augment(x, m, rng):
    # random horizontal flip, small rotation via numpy roll-free affine ignored; keep flip + brightness
    if rng.random() < 0.5:
        x = x[:, ::-1]
        m = m[:, ::-1]
    if rng.random() < 0.3:
        k = rng.uniform(0.85, 1.15)
        x = np.clip(x.astype(np.float32) * k, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(x), np.ascontiguousarray(m)


def _auc_bin(y, p):
    y = np.asarray(y)
    p = np.asarray(p)
    pos = y == 1
    n_pos = int(pos.sum()); n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(p)
    ranks = np.empty(len(p), dtype=np.float64)
    ranks[order] = np.arange(1, len(p) + 1)
    sorted_p = p[order]
    i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and sorted_p[j + 1] == sorted_p[i]:
            j += 1
        if j > i:
            avg = (i + j + 2) / 2.0
            ranks[order[i:j + 1]] = avg
        i = j + 1
    return float((ranks[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def macro_auc(y, p):
    y = np.asarray(y); p = np.asarray(p)
    return float(np.mean([_auc_bin((y == c).astype(int), p[:, c]) for c in range(p.shape[1])]))


def macro_f1(y, pred):
    y = np.asarray(y); pred = np.asarray(pred)
    f1s = []
    for c in range(3):
        tp = int(((pred == c) & (y == c)).sum())
        fp = int(((pred == c) & (y != c)).sum())
        fn = int(((pred != c) & (y == c)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * prec * rec / (prec + rec) if prec + rec else 0.0)
    return float(np.mean(f1s))



def boot_ci(y, p, n=500, seed=0):
    rng = np.random.RandomState(seed)
    vals = []
    idx = np.arange(len(y))
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) < 3:
            continue
        try:
            vals.append(macro_auc(y[b], p[b]))
        except ValueError:
            continue
    vals = np.array(vals)
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def train_arm(arm, X, M, y, folds, seed_base):
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oof = np.zeros((len(y), 3), dtype=np.float32)
    per_fold = []
    for k in range(5):
        seed_all(seed_base + k)
        tr = np.where(folds != k)[0]
        va = np.where(folds == k)[0]
        model = densenet121(weights="DEFAULT")
        model.classifier = nn.Linear(model.classifier.in_features, 3)
        model = model.to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        rng = np.random.RandomState(seed_base + 100 + k)
        for ep in range(EPOCHS):
            model.train()
            order = rng.permutation(len(tr))
            for s in range(0, len(order), BS):
                b = tr[order[s:s + BS]]
                xs, ms = [], []
                for i in b:
                    xa, ma = augment(X[i].copy(), M[i].copy(), rng)
                    xs.append(apply_arm(xa, ma, arm))
                    ms.append(int(y[i]))
                xb = torch.from_numpy(np.stack(xs)).float().to(dev)
                yb = torch.from_numpy(np.array(ms)).long().to(dev)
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
                xs = np.stack([apply_arm(X[i], M[i], arm) for i in b])
                xb = torch.from_numpy(xs).float().to(dev)
                probs.append(F.softmax(model(xb), dim=1).cpu().numpy())
        p = np.concatenate(probs)
        oof[va] = p
        per_fold.append({
            "fold": k,
            "macro_auc": round(float(macro_auc(y[va], p)), 4),
            "macro_f1": round(float(macro_f1(y[va], p.argmax(1))), 4),
            "recall": [round(float(r), 4) for r in
                       [(p[y[va] == c].argmax(1) == c).mean() for c in range(3)]],
            "confusion": np.zeros((3, 3), dtype=int).tolist(),
        })
        cm = np.zeros((3, 3), dtype=int)
        for t, q in zip(y[va], p.argmax(1)):
            cm[t, q] += 1
        per_fold[-1]["confusion"] = cm.tolist()
        torch.save(model.state_dict(), os.path.join(W, f"{arm}_fold{k}.pt"))
        print(f"[{arm}] fold {k} auc={per_fold[-1]['macro_auc']} f1={per_fold[-1]['macro_f1']}", flush=True)
    aucs = [f["macro_auc"] for f in per_fold]
    f1s = [f["macro_f1"] for f in per_fold]
    cm = np.zeros((3, 3), dtype=int)
    for f in per_fold:
        cm += np.array(f["confusion"])
    res = {
        "arm": arm, "n": int(len(y)), "epochs": EPOCHS, "size": SIZE, "fold_scheme": "frozen_v2 rep0",
        "macro_auc_mean": round(float(np.mean(aucs)), 4),
        "macro_auc_std": round(float(np.std(aucs)), 4),
        "macro_auc_ci95": boot_ci(y, oof, seed=7),
        "macro_f1_mean": round(float(np.mean(f1s)), 4),
        "pooled_confusion": cm.tolist(),
        "per_fold": per_fold,
    }
    with open(os.path.join(OUT, f"arm_{arm}.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, f"oof_{arm}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row", "y", "p0", "p1", "p2"])
        for i in range(len(y)):
            w.writerow([i, int(y[i]), f"{oof[i,0]:.6f}", f"{oof[i,1]:.6f}", f"{oof[i,2]:.6f}"])
    print(f"[{arm}] mean auc={res['macro_auc_mean']} ci={res['macro_auc_ci95']}", flush=True)
    return res, oof


def occlusion_eval(X, M, y, folds):
    """Re-evaluate full-arm fold models on the same validation images under 3 input variants."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    variants = {"original": "full", "edge_zeroed": "borderzero", "lung_limited": "lung"}
    out = {v: {"oof": np.zeros((len(y), 3), dtype=np.float32)} for v in variants}
    for k in range(5):
        va = np.where(folds == k)[0]
        model = densenet121(weights=None)
        model.classifier = nn.Linear(model.classifier.in_features, 3)
        model.load_state_dict(torch.load(os.path.join(W, f"full_fold{k}.pt"), map_location=dev))
        model.to(dev).eval()
        for name, mode in variants.items():
            xs = []
            for i in va:
                img = X[i].astype(np.float32) / 255.0
                if mode == "full":
                    arr = img
                elif mode == "borderzero":
                    arr = img * (1.0 - RING[..., None])
                else:
                    arr = img * M[i][..., None]
                chw = ((arr.transpose(2, 0, 1)) - MEAN) / STD
                xs.append(np.ascontiguousarray(chw.astype(np.float32)))
            with torch.no_grad():
                p = F.softmax(model(torch.from_numpy(np.stack(xs)).float().to(dev)), 1).cpu().numpy()
            out[name]["oof"][va] = p
    res = {}
    for v, d in out.items():
        res[v] = {
            "macro_auc": round(float(macro_auc(y, d["oof"])), 4),
            "macro_auc_ci95": boot_ci(y, d["oof"], seed=9),
            "macro_f1": round(float(macro_f1(y, d["oof"].argmax(1))), 4),
        }
        with open(os.path.join(OUT, f"oof_occl_{v}.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["row", "y", "p0", "p1", "p2"])
            for i in range(len(y)):
                w.writerow([i, int(y[i]), f"{d['oof'][i,0]:.6f}", f"{d['oof'][i,1]:.6f}", f"{d['oof'][i,2]:.6f}"])
    with open(os.path.join(OUT, "occlusion.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("occlusion:", json.dumps(res, ensure_ascii=False), flush=True)
    return res


def main():
    rows = load_rows()
    X, M, y = build_arrays(rows)
    folds = np.array([int(r["rep0"]) for r in rows])
    print(f"same-sample n={len(rows)} class={np.bincount(y).tolist()} folds={np.bincount(folds).tolist()}", flush=True)
    meta = {
        "n": len(rows), "classes": np.bincount(y).tolist(),
        "folds": np.bincount(folds).tolist(), "seed_base": SEED,
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "split": "frozen_v2 rep0", "size": SIZE, "epochs": EPOCHS, "bs": BS, "lr": LR,
        "note": "all arms share identical rows, folds, seeds, epochs; only input pixels differ",
    }
    with open(os.path.join(OUT, "run_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    summary = {}
    for arm in ARMS:
        summary[arm], _ = train_arm(arm, X, M, y, folds, SEED)
    summary["occlusion"] = occlusion_eval(X, M, y, folds)
    with open(os.path.join(OUT, "same_sample_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()

