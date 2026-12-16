# -*- coding: utf-8 -*-
"""P7 multi-task ablation on frozen_v2 dev (rep0, 5 folds, no test/calib touched).

Arms (all on the same 2,431 dev rows, same folds/seed/epochs as the P6 formal baseline):
  single : P6 single-task baseline (reused from p6_formal rep0 OOF/weights, not retrained)
  abn    : + abnormal coarse head (2-class) + hierarchy consistency KL(abn || [p0, p1+p2])
  roi    : mask-bbox ROI crop on rows with an official lung mask (1,898 rows); other rows
           keep the plain resize (coverage reported; NO segmentation head)
  full   : roi input + abn head + consistency + U-Net decoder seg head (denseblock2/3),
           BCE+Dice on rows with a mask, fixed weights (1.0 / 0.3 / 0.1 / 0.05)
           -- uncertainty weighting is replaced by fixed weights (plan allows this with a note)

Protocol identical to P6: DenseNet121 ImageNet init, 160x160, ImageNet normalization,
10 epochs, AdamW 1e-4, wd 1e-4, cosine, label smoothing 0.05, flip+brightness aug,
no early stopping, no test-time tuning. Paired cluster bootstrap vs single baseline.

Outputs -> cxr-tri/experiments/p7/
  summary.json, oof_{arm}.csv, weights/{arm}_fold{k}.pt
"""
import csv
import hashlib
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.models import densenet121

from cxr_config import WS
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2")
from cxr_config import ORIG
OUT = os.path.join(WS, "cxr-tri", "experiments", "p7")
W = os.path.join(OUT, "weights")
os.makedirs(W, exist_ok=True)

SIZE = 160
EPOCHS = 10
BS = 64
LR = 1e-4
WD = 1e-4
SMOOTH = 0.05
SEED = 2026
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CLASSES = ["Normal", "Lung_Opacity", "Viral Pneumonia"]
W_ABN = 0.3
W_CONS = 0.05
W_SEG = 0.1
ARMS = ["abn", "roi", "full"]


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def mask_index():
    idx = {}
    for cls in CLASSES:
        d = os.path.join(ORIG, cls, "masks")
        for fn in os.listdir(d):
            idx[(cls.lower(), os.path.splitext(fn)[0].lower())] = os.path.join(d, fn)
    return idx


def load_rows():
    idx = mask_index()
    rows = []
    for r in csv.DictReader(open(os.path.join(MAN, "dev_folds_v2.csv"), newline="", encoding="utf-8")):
        r["mask_path"] = ""
        if r.get("mask_available") == "1" and "/" in r.get("orig", ""):
            ocls, obase = r["orig"].split("/")
            mp = idx.get((ocls.lower(), obase.lower()))
            if mp:
                r["mask_path"] = mp
        rows.append(r)
    return rows


def load_arrays(rows):
    n = len(rows)
    X = np.zeros((n, SIZE, SIZE, 3), dtype=np.uint8)
    Xr = np.zeros_like(X)
    M = np.zeros((n, SIZE, SIZE), dtype=np.uint8)
    has = np.zeros(n, dtype=bool)
    y = np.zeros(n, dtype=np.int64)
    for i, r in enumerate(rows):
        img = Image.open(r["path"]).convert("RGB")
        X[i] = np.asarray(img.resize((SIZE, SIZE), Image.BILINEAR))
        Xr[i] = X[i]
        if r["mask_path"]:
            m = Image.open(r["mask_path"]).convert("L")
            mfull = np.asarray(m.resize(img.size, Image.BILINEAR)) > 127
            ys, xs = np.where(mfull)
            if len(xs):
                x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
                pad = int(0.03 * max(x1 - x0 + 1, y1 - y0 + 1))
                box = (max(0, x0 - pad), max(0, y0 - pad),
                       min(img.size[0], x1 + 1 + pad), min(img.size[1], y1 + 1 + pad))
                Xr[i] = np.asarray(img.crop(box).resize((SIZE, SIZE), Image.BILINEAR))
            M[i] = (np.asarray(m.resize((SIZE, SIZE), Image.BILINEAR)) > 127).astype(np.uint8)
            has[i] = True
        y[i] = int(r["label"])
    return X, Xr, M, has, y


def to_tensor(imgs_u8):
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


def paired_boot(y, p_a, p_b, clusters, n=2000, seed=0):
    """Cluster-resampled paired delta (A - B). Returns delta, CI95, bootstrap p (two-sided)."""
    rng = np.random.RandomState(seed)
    uniq = np.unique(clusters)
    members = {c: np.where(clusters == c)[0] for c in uniq}
    vals = []
    for _ in range(n):
        pick = rng.choice(uniq, len(uniq), replace=True)
        idx = np.concatenate([members[c] for c in pick])
        if len(np.unique(y[idx])) < 3:
            continue
        vals.append(macro_auc(y[idx], p_a[idx]) - macro_auc(y[idx], p_b[idx]))
    vals = np.array(vals)
    p = 2 * min(float((vals <= 0).mean()), float((vals >= 0).mean()))
    p = min(1.0, max(p, 1.0 / len(vals)))
    return {
        "delta_macro_auc": round(float(macro_auc(y, p_a) - macro_auc(y, p_b)), 6),
        "ci95": [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)],
        "p_boot": round(p, 4),
        "n_resamples": int(len(vals)),
    }


class CXRNet(nn.Module):
    """DenseNet121 + optional abnormal head and U-Net decoder seg head (denseblock2/3)."""

    def __init__(self, with_abn=False, with_seg=False):
        super().__init__()
        base = densenet121(weights="DEFAULT")
        base.classifier = nn.Linear(base.classifier.in_features, 3)
        self.base = base
        self.with_abn = with_abn
        self.with_seg = with_seg
        if with_abn:
            self.abn_head = nn.Linear(base.classifier.in_features, 2)
        if with_seg:
            self.seg_c2 = nn.Conv2d(512, 64, 1)
            self.seg_c3 = nn.Conv2d(1024, 64, 1)
            self.seg_fuse = nn.Sequential(
                nn.Conv2d(128, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, 1, 1))

    def forward(self, x):
        feats = {}
        for name, layer in self.base.features.named_children():
            x = layer(x)
            if self.with_seg and name in ("denseblock2", "denseblock3"):
                feats[name] = x
        out = F.relu(x, inplace=False)
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        res = {"logits": self.base.classifier(out)}
        if self.with_abn:
            res["abn"] = self.abn_head(out)
        if self.with_seg:
            h2 = F.relu(self.seg_c2(feats["denseblock2"]))
            h3 = F.relu(self.seg_c3(feats["denseblock3"]))
            h3 = F.interpolate(h3, size=h2.shape[-2:], mode="bilinear", align_corners=False)
            h = F.relu(self.seg_fuse(torch.cat([h2, h3], 1)))
            res["seg"] = h
        return res


def train_arm(arm, X, Xr, M, has, y, folds, device, t0):
    Xin = Xr if arm in ("roi", "full") else X
    with_abn = arm in ("abn", "full")
    with_seg = arm == "full"
    oof = np.zeros((len(y), 3), dtype=np.float32)
    fold_metrics = []
    for k in range(5):
        seed_all(SEED + k)
        tr = np.where(folds != k)[0]
        va = np.where(folds == k)[0]
        model = CXRNet(with_abn, with_seg).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        rng = np.random.RandomState(SEED + 7 + k)
        for ep in range(EPOCHS):
            model.train()
            order = rng.permutation(len(tr))
            for s in range(0, len(order), BS):
                b = tr[order[s:s + BS]]
                imgs = Xin[b].copy()
                flip = rng.random(len(b)) < 0.5
                if flip.any():
                    imgs[flip] = imgs[flip][:, :, ::-1]
                kk = rng.uniform(0.88, 1.12, size=(len(b), 1, 1, 1)).astype(np.float32)
                imgs = np.clip(imgs.astype(np.float32) * kk, 0, 255).astype(np.uint8)
                xb = to_tensor(imgs).to(device)
                yb = torch.from_numpy(y[b]).long().to(device)
                out = model(xb)
                loss = F.cross_entropy(out["logits"], yb, label_smoothing=SMOOTH)
                if with_abn:
                    yab = (yb > 0).long()
                    loss = loss + W_ABN * F.cross_entropy(out["abn"], yab, label_smoothing=SMOOTH)
                    p = F.softmax(out["logits"], 1)
                    agg = torch.stack([p[:, 0], p[:, 1] + p[:, 2]], 1).clamp_min(1e-8)
                    pa = F.softmax(out["abn"], 1)
                    loss = loss + W_CONS * F.kl_div(torch.log(agg), pa, reduction="batchmean")
                if with_seg:
                    hb = has[b]
                    if hb.any():
                        seg_logit = F.interpolate(out["seg"], size=(SIZE, SIZE),
                                                  mode="bilinear", align_corners=False).squeeze(1)
                        mt = torch.from_numpy(M[b]).float().to(device)
                        vb = torch.from_numpy(hb.astype(np.float32)).to(device)[:, None, None]
                        bce = F.binary_cross_entropy_with_logits(seg_logit, mt, reduction="none")
                        seg_bce = (bce * vb).sum() / (vb.sum() * SIZE * SIZE + 1e-6)
                        prob = torch.sigmoid(seg_logit)
                        inter = (prob * mt * vb).sum()
                        den = (prob * vb).sum() + (mt * vb).sum()
                        dice = 1 - (2 * inter + 1) / (den + 1)
                        loss = loss + W_SEG * (seg_bce + dice)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            sched.step()
        model.eval()
        probs = []
        with torch.no_grad():
            for s in range(0, len(va), BS):
                b = va[s:s + BS]
                xb = to_tensor(Xin[b]).to(device)
                probs.append(F.softmax(model(xb)["logits"], dim=1).cpu().numpy())
        p = np.concatenate(probs)
        oof[va] = p
        fold_metrics.append({
            "fold": k,
            "macro_auc": round(macro_auc(y[va], p), 4),
            "macro_f1": round(macro_f1(y[va], p.argmax(1)), 4),
        })
        torch.save(model.state_dict(), os.path.join(W, "%s_fold%d.pt" % (arm, k)))
        print("%s fold%d auc=%.4f f1=%.4f (%ds)" % (
            arm, k, fold_metrics[-1]["macro_auc"], fold_metrics[-1]["macro_f1"], time.time() - t0), flush=True)
        del model
        torch.cuda.empty_cache()
    return oof, fold_metrics


def load_single(rows):
    """Reuse p6_formal rep0 OOF (same rows/folds/seed as the single-task baseline)."""
    d = {}
    for r in csv.DictReader(open(os.path.join(WS, "cxr-tri", "experiments", "p6_formal", "oof_formal.csv"),
                                 newline="", encoding="utf-8")):
        if r["rep"] == "0":
            d[r["path"]] = r
    p = np.zeros((len(rows), 3), dtype=np.float32)
    oof_csv = []
    folds = []
    for i, r in enumerate(rows):
        pr = d[r["path"]]
        p[i] = [float(pr["p0"]), float(pr["p1"]), float(pr["p2"])]
        folds.append(int(pr["fold"]))
    return p, np.array(folds)


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_rows()
    X, Xr, M, has, y = load_arrays(rows)
    folds = np.array([int(r["rep0"]) for r in rows])
    clusters = np.array([int(r["cluster"]) for r in rows])
    p_single, folds_single = load_single(rows)
    assert (folds_single == folds).all(), "row order mismatch vs p6_formal oof"
    n_mask = int(has.sum())
    print("n=%d mask=%d (%.1f%%) folds=%s" % (
        len(rows), n_mask, 100.0 * n_mask / len(rows), np.bincount(folds).tolist()), flush=True)

    config = {
        "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
        "split": "frozen_v2 dev", "n": len(rows), "rep": 0, "folds": 5, "epochs": EPOCHS,
        "batch": BS, "lr": LR, "wd": WD, "label_smoothing": SMOOTH, "size": SIZE,
        "normalize": "imagenet", "seed_base": SEED, "early_stopping": False,
        "weights": {"cls3": 1.0, "abn": W_ABN, "cons": W_CONS, "seg": W_SEG,
                    "note": "fixed weights (plan 8.5 allows fixed weights with a note); "
                            "uncertainty weighting not implemented"},
        "roi": "mask-bbox crop (3% pad) on rows with mask; plain resize otherwise",
        "mask_rows": n_mask, "mask_coverage": round(float(n_mask) / len(rows), 4),
        "single_source": "p6_formal rep0 OOF reused (same protocol/seed/folds)",
        "calib_test": "untouched", "torch": torch.__version__, "device": str(device),
    }
    json.dump(config, open(os.path.join(OUT, "config.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    oofs = {"single": p_single}
    results = {}
    single_auc = macro_auc(y, p_single)
    results["single"] = {
        "source": "p6_formal rep0",
        "pooled_macro_auc": round(single_auc, 6),
        "pooled_macro_f1": round(macro_f1(y, p_single.argmax(1)), 6),
        "ci95_cluster": cluster_boot(y, p_single, clusters, seed=11),
    }
    for arm in ARMS:
        oof, fold_metrics = train_arm(arm, X, Xr, M, has, y, folds, device, t0)
        oofs[arm] = oof
        results[arm] = {
            "pooled_macro_auc": round(macro_auc(y, oof), 6),
            "pooled_macro_f1": round(macro_f1(y, oof.argmax(1)), 6),
            "ci95_cluster": cluster_boot(y, oof, clusters, seed=11),
            "fold_macro_auc_mean": round(float(np.mean([f["macro_auc"] for f in fold_metrics])), 4),
            "fold_macro_auc_std": round(float(np.std([f["macro_auc"] for f in fold_metrics])), 4),
            "folds": fold_metrics,
            "vs_single": paired_boot(y, oof, p_single, clusters, seed=21),
        }
        print(arm, json.dumps(results[arm]["vs_single"], ensure_ascii=False), flush=True)

    # single fold summary for completeness
    sfold = [macro_auc(y[folds == k], p_single[folds == k]) for k in range(5)]
    results["single"]["fold_macro_auc_mean"] = round(float(np.mean(sfold)), 4)
    results["single"]["fold_macro_auc_std"] = round(float(np.std(sfold)), 4)

    for arm, oof in oofs.items():
        fn = os.path.join(OUT, "oof_%s.csv" % arm)
        with open(fn, "w", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            wr.writerow(["path", "class", "cluster", "fold", "y", "p0", "p1", "p2"])
            for i, r in enumerate(rows):
                wr.writerow([r["path"], r["class"], r["cluster"], int(folds[i]), int(y[i]),
                             round(float(oof[i, 0]), 6), round(float(oof[i, 1]), 6),
                             round(float(oof[i, 2]), 6)])

    summary = {"config": config, "arms": results, "elapsed_sec": round(time.time() - t0, 1)}
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("DONE", round(time.time() - t0, 1))


if __name__ == "__main__":
    main()
