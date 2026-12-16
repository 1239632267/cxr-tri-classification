# -*- coding: utf-8 -*-
"""P8 strong-regularization ablation on frozen_v2 dev (rep0, 5 folds, no test/calib touched).

Arms (same 2,431 dev rows, same folds/seed/epochs as the P6 formal baseline):
  none     : P6 single-task baseline (reused from p6_formal rep0, not retrained)
  randaug  : torchvision RandAugment(num_ops=2, magnitude=7) replacing flip+brightness
  fact     : baseline flip+brightness + Fourier amplitude interpolation with a random
             batch partner (beta=0.1, phase kept) -- FACT simplified version
  mixstyle : baseline flip+brightness + MixStyle(p=0.3) on denseblock2 features
             (alpha=0.1, beta=0.1)

Protocol identical to P6: DenseNet121 ImageNet init, 160x160, ImageNet normalization,
10 epochs, AdamW 1e-4, wd 1e-4, cosine, label smoothing 0.05, no early stopping.
Evaluation: pooled OOF macro-AUC / macro-F1 + paired cluster bootstrap vs none
(rebuilds P6 rep0 baseline); corruption matrix copied verbatim from corruption_eval.py
(9 input conditions) evaluated per arm, MRER = (E_c - E_clean)/E_clean.

Outputs -> cxr-tri/experiments/p8/
  summary.json, corruption.json, oof_{arm}.csv, weights/{arm}_fold{k}.pt
"""
import csv
import hashlib
import io
import json
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torchvision.models import densenet121
from torchvision.transforms import RandAugment

from cxr_config import WS
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2")
OUT = os.path.join(WS, "cxr-tri", "experiments", "p8")
W = os.path.join(OUT, "weights")
os.makedirs(W, exist_ok=True)

SIZE = 160
EPOCHS = 10
BS = 64
LR = 1e-4
WD = 1e-4
SMOOTH = 0.05
SEED = 2026
BETA = 0.1
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
MEAN_T = torch.tensor(MEAN.reshape(1, 3, 1, 1))
STD_T = torch.tensor(STD.reshape(1, 3, 1, 1))
CLASSES = ["Normal", "Lung_Opacity", "Viral Pneumonia"]
ARMS = [a for a in os.environ.get("P8_ARMS", "randaug,fact,mixstyle").split(",") if a]
DO_CORRUPTION = os.environ.get("P8_CORRUPTION", "1") == "1"
VARIANTS = ["clean", "gauss_0.02", "gauss_0.05", "gauss_0.10",
            "blur_1", "blur_2", "contrast_0.6", "contrast_1.5", "jpeg_30"]
RA = RandAugment(num_ops=2, magnitude=7, fill=0)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_rows():
    return list(csv.DictReader(open(os.path.join(MAN, "dev_folds_v2.csv"), newline="", encoding="utf-8")))


def load_arrays(rows):
    n = len(rows)
    X = np.zeros((n, SIZE, SIZE, 3), dtype=np.uint8)
    y = np.zeros(n, dtype=np.int64)
    for i, r in enumerate(rows):
        img = Image.open(r["path"]).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        X[i] = np.asarray(img)
        y[i] = int(r["label"])
    return X, y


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


def corrupt(X, name):
    out = X.copy()
    if name == "clean":
        return out
    if name.startswith("gauss"):
        s = float(name.split("_")[1]) * 255.0
        rng = np.random.RandomState(7)
        noise = rng.normal(0, s, size=X.shape).astype(np.float32)
        return np.clip(X.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if name.startswith("blur"):
        rad = float(name.split("_")[1])
        for i in range(len(X)):
            im = Image.fromarray(X[i]).filter(ImageFilter.GaussianBlur(rad))
            out[i] = np.asarray(im)
        return out
    if name.startswith("contrast"):
        c = float(name.split("_")[1])
        mid = 127.5
        return np.clip((X.astype(np.float32) - mid) * c + mid, 0, 255).astype(np.uint8)
    raise ValueError(name)


def apply_jpeg(X, q):
    out = np.zeros_like(X)
    for i in range(len(X)):
        buf = io.BytesIO()
        Image.fromarray(X[i]).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        out[i] = np.asarray(Image.open(buf).convert("RGB"))
    return out


def to_norm_nhwc(imgs_u8):
    x = imgs_u8.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


class MixStyle(nn.Module):
    def __init__(self, p=0.3, alpha=0.1, beta=0.1):
        super().__init__()
        self.p = p; self.alpha = alpha; self.beta = beta

    def forward(self, x):
        if not self.training or self.p <= 0 or x.size(0) < 2:
            return x
        if torch.rand(1).item() > self.p:
            return x
        B = x.size(0)
        perm = torch.randperm(B, device=x.device)
        lam = torch.distributions.Beta(torch.tensor(self.alpha), torch.tensor(self.beta)).sample(
            (B, 1, 1, 1)).to(x.device)
        xp = x[perm]
        mu = x.mean(dim=(2, 3), keepdim=True)
        var = x.var(dim=(2, 3), keepdim=True, unbiased=False) + 1e-6
        mup = xp.mean(dim=(2, 3), keepdim=True)
        varp = xp.var(dim=(2, 3), keepdim=True, unbiased=False) + 1e-6
        mu2 = lam * mu + (1 - lam) * mup
        var2 = lam * var + (1 - lam) * varp
        return (x - mu) / var.sqrt() * var2.sqrt() + mu2


class MixStyleDenseNet(nn.Module):
    def __init__(self, base, ms):
        super().__init__()
        self.base = base
        self.ms = ms

    def forward(self, x):
        for name, layer in self.base.features.named_children():
            x = layer(x)
            if name == "denseblock2":
                x = self.ms(x)
        x = F.relu(x, inplace=False)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = torch.flatten(x, 1)
        return self.base.classifier(x)


def build_model(arm, pretrained=True):
    base = densenet121(weights="DEFAULT" if pretrained else None)
    base.classifier = nn.Linear(base.classifier.in_features, 3)
    if arm == "mixstyle":
        return MixStyleDenseNet(base, MixStyle(p=0.3))
    return base


def logits_of(arm, model, xb):
    out = model(xb)
    return out if not isinstance(out, dict) else out["logits"]


def train_arm(arm, X, y, folds, device, t0):
    oof = np.zeros((len(y), 3), dtype=np.float32)
    fold_metrics = []
    for k in range(5):
        seed_all(SEED + k)
        tr = np.where(folds != k)[0]
        va = np.where(folds == k)[0]
        model = build_model(arm, pretrained=True).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        rng = np.random.RandomState(SEED + 7 + k)
        for ep in range(EPOCHS):
            model.train()
            order = rng.permutation(len(tr))
            for s in range(0, len(order), BS):
                b = tr[order[s:s + BS]]
                imgs = X[b].copy()
                if arm == "randaug":
                    for j in range(len(imgs)):
                        imgs[j] = np.asarray(RA(Image.fromarray(imgs[j])).convert("RGB"))
                else:
                    flip = rng.random(len(imgs)) < 0.5
                    if flip.any():
                        imgs[flip] = imgs[flip][:, :, ::-1]
                    kk = rng.uniform(0.88, 1.12, size=(len(imgs), 1, 1, 1)).astype(np.float32)
                    imgs = np.clip(imgs.astype(np.float32) * kk, 0, 255).astype(np.uint8)
                xb = torch.from_numpy(imgs).float().div_(255.0).permute(0, 3, 1, 2).contiguous().to(device)
                if arm == "fact":
                    perm = torch.randperm(xb.size(0), device=device)
                    f = torch.fft.rfft2(xb, dim=(-2, -1))
                    fp = f[perm]
                    amp = (1 - BETA) * f.abs() + BETA * fp.abs()
                    ph = torch.angle(f)
                    xb = torch.fft.irfft2(torch.polar(amp, ph), s=(SIZE, SIZE),
                                          dim=(-2, -1)).clamp(0, 1)
                xb = (xb - MEAN_T.to(device)) / STD_T.to(device)
                yb = torch.from_numpy(y[b]).long().to(device)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(logits_of(arm, model, xb), yb, label_smoothing=SMOOTH)
                loss.backward()
                opt.step()
            sched.step()
        model.eval()
        probs = []
        with torch.no_grad():
            for s in range(0, len(va), BS):
                b = va[s:s + BS]
                xb = to_norm_nhwc(X[b]).to(device)
                logits = logits_of(arm, model, xb)
                probs.append(F.softmax(logits, dim=1).cpu().numpy())
        p = np.concatenate(probs)
        oof[va] = p
        fold_metrics.append({
            "fold": k,
            "macro_auc": round(macro_auc(y[va], p), 4),
            "macro_f1": round(macro_f1(y[va], p.argmax(1)), 4),
        })
        torch.save(model.state_dict() if arm != "mixstyle" else model.state_dict(),
                   os.path.join(W, "%s_fold%d.pt" % (arm, k)))
        print("%s fold%d auc=%.4f f1=%.4f (%ds)" % (
            arm, k, fold_metrics[-1]["macro_auc"], fold_metrics[-1]["macro_f1"], time.time() - t0), flush=True)
        del model
        torch.cuda.empty_cache()
    return oof, fold_metrics


def load_models(arm, device):
    """Load the 5 fold models of an arm; for 'none' load the p6_formal rep0 weights."""
    models = []
    for k in range(5):
        if arm == "none":
            path = os.path.join(WS, "cxr-tri", "experiments", "p6_formal", "weights", "formal_r0_f%d.pt" % k)
            model = densenet121(weights=None)
            model.classifier = nn.Linear(model.classifier.in_features, 3)
        else:
            path = os.path.join(W, "%s_fold%d.pt" % (arm, k))
            model = build_model(arm, pretrained=False)
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        models.append(model.to(device).eval())
    return models


def oof_corruption(arm, models, X, y, folds, device, variant):
    Xi = X if variant == "clean" else (apply_jpeg(X, int(variant.split("_")[1]))
                                       if variant.startswith("jpeg") else corrupt(X, variant))
    oof = np.zeros((len(y), 3), dtype=np.float32)
    with torch.no_grad():
        for k, model in enumerate(models):
            va = np.where(folds == k)[0]
            for s in range(0, len(va), 64):
                b = va[s:s + 64]
                xb = to_norm_nhwc(Xi[b]).to(device)
                out = model(xb)
                if isinstance(out, dict):
                    out = out["logits"]
                oof[b] = F.softmax(out, dim=1).cpu().numpy()
    acc = float((oof.argmax(1) == y).mean())
    return oof, {
        "accuracy": round(acc, 4),
        "macro_auc": round(macro_auc(y, oof), 4),
        "error_rate": round(1 - acc, 4),
    }


def load_single(rows):
    d = {}
    for r in csv.DictReader(open(os.path.join(WS, "cxr-tri", "experiments", "p6_formal", "oof_formal.csv"),
                                 newline="", encoding="utf-8")):
        if r["rep"] == "0":
            d[r["path"]] = r
    p = np.zeros((len(rows), 3), dtype=np.float32)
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
    X, y = load_arrays(rows)
    folds = np.array([int(r["rep0"]) for r in rows])
    clusters = np.array([int(r["cluster"]) for r in rows])
    p_none, folds_none = load_single(rows)
    assert (folds_none == folds).all(), "row order mismatch vs p6_formal oof"
    print("n=%d folds=%s arms=%s" % (len(rows), np.bincount(folds).tolist(), ARMS), flush=True)

    config = {
        "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
        "split": "frozen_v2 dev", "n": len(rows), "rep": 0, "folds": 5, "epochs": EPOCHS,
        "batch": BS, "lr": LR, "wd": WD, "label_smoothing": SMOOTH, "size": SIZE,
        "normalize": "imagenet", "seed_base": SEED, "early_stopping": False,
        "arms": {"none": "p6_formal rep0 OOF reused",
                 "randaug": "torchvision RandAugment(num_ops=2, magnitude=7), replaces flip+brightness",
                 "fact": "flip+brightness + rfft2 amplitude interp beta=0.1 with random batch partner, phase kept",
                 "mixstyle": "flip+brightness + MixStyle(p=0.3, alpha=0.1, beta=0.1) on denseblock2"},
        "corruptions": VARIANTS, "mrer_def": "(E_c - E_clean)/E_clean per corruption, averaged",
        "calib_test": "untouched", "torch": torch.__version__, "device": str(device),
    }
    json.dump(config, open(os.path.join(OUT, "config.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    oofs = {"none": p_none}
    results = {}
    results["none"] = {
        "source": "p6_formal rep0",
        "pooled_macro_auc": round(macro_auc(y, p_none), 6),
        "pooled_macro_f1": round(macro_f1(y, p_none.argmax(1)), 6),
        "ci95_cluster": cluster_boot(y, p_none, clusters, seed=11),
    }
    for arm in ARMS:
        oof, fold_metrics = train_arm(arm, X, y, folds, device, t0)
        oofs[arm] = oof
        results[arm] = {
            "pooled_macro_auc": round(macro_auc(y, oof), 6),
            "pooled_macro_f1": round(macro_f1(y, oof.argmax(1)), 6),
            "ci95_cluster": cluster_boot(y, oof, clusters, seed=11),
            "fold_macro_auc_mean": round(float(np.mean([f["macro_auc"] for f in fold_metrics])), 4),
            "fold_macro_auc_std": round(float(np.std([f["macro_auc"] for f in fold_metrics])), 4),
            "folds": fold_metrics,
            "vs_none": paired_boot(y, oof, p_none, clusters, seed=21),
        }
        print(arm, json.dumps(results[arm]["vs_none"], ensure_ascii=False), flush=True)

    sfold = [macro_auc(y[folds == k], p_none[folds == k]) for k in range(5)]
    results["none"]["fold_macro_auc_mean"] = round(float(np.mean(sfold)), 4)
    results["none"]["fold_macro_auc_std"] = round(float(np.std(sfold)), 4)

    if DO_CORRUPTION:
        corr = {}
        for arm in ["none"] + ARMS:
            models = load_models(arm, device)
            arm_corr = {}
            clean_err = None
            for v in VARIANTS:
                _, m = oof_corruption(arm, models, X, y, folds, device, v)
                arm_corr[v] = m
                if v == "clean":
                    clean_err = m["error_rate"]
                print("corr", arm, v, m, flush=True)
            for v in VARIANTS:
                if v != "clean":
                    arm_corr[v]["mrer"] = round((arm_corr[v]["error_rate"] - clean_err) / max(clean_err, 1e-9), 4)
            arm_corr["summary"] = {
                "clean_accuracy": round(1 - clean_err, 4),
                "mean_mrer": round(float(np.mean([arm_corr[v]["mrer"] for v in VARIANTS if v != "clean"])), 4),
            }
            corr[arm] = arm_corr
            json.dump(corr, open(os.path.join(OUT, "corruption.json"), "w", encoding="utf-8"),
                      ensure_ascii=False, indent=2)
            del models
            torch.cuda.empty_cache()
        results["corruption"] = {arm: corr[arm]["summary"] for arm in corr}

    for arm, oof in oofs.items():
        with open(os.path.join(OUT, "oof_%s.csv" % arm), "w", newline="", encoding="utf-8") as f:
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
