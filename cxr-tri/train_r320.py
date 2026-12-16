"""Experiment: 5-fold training at 320x320 (rep0 folds), DenseNet121, identical
protocol to the formal baseline except input resolution. Weights -> r320/weights.

Purpose: give Grad-CAM a finer feature grid (denseblock3 is 10x10 at 320, vs the
5x5 norm5 map at 160) and a higher-resolution input, then re-run the same
localisation probe.
"""
import csv
import json
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import densenet121
from PIL import Image

from cxr_config import WS
FOLDS = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2", "dev_folds_v2.csv")
OUT = os.path.join(WS, "cxr-tri", "experiments", "r320")
W = os.path.join(OUT, "weights")
SIZE = 320
EPOCHS = int(os.environ.get("CXR_EPOCHS", 10))
BS = int(os.environ.get("CXR_BATCH", 20))
LR = 1e-4
WD = 1e-4
SMOOTH = 0.05
CLASSES = ["Normal", "Lung_Opacity", "Viral"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_rows():
    rows = []
    with open(FOLDS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["label"] = int(r["label"])
            r["fold"] = int(r["rep0"])
            rows.append(r)
    return rows


def load_images(rows):
    X = np.zeros((len(rows), SIZE, SIZE, 3), dtype=np.uint8)
    for i, r in enumerate(rows):
        img = Image.open(r["path"]).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR)
        X[i] = np.asarray(img, dtype=np.uint8)
    return X


def norm(x):
    x = x.astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(0, 3, 1, 2)


def main():
    os.makedirs(W, exist_ok=True)
    torch.backends.cudnn.benchmark = True
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", dev, flush=True)
    rows = load_rows()
    y = np.array([r["label"] for r in rows])
    X = load_images(rows)
    print("dev", len(rows), "size", SIZE, flush=True)
    res = {"size": SIZE, "epochs": EPOCHS, "folds": {}, "config": {
        "batch": BS, "lr": LR, "wd": WD, "label_smoothing": SMOOTH,
        "normalize": "imagenet", "opt": "AdamW", "sched": "cosine",
        "seed_base": 2026, "resize": "bilinear", "flip": 0.5, "scale": [0.88, 1.12]}}
    for fold in range(5):
        wpath = os.path.join(W, "r320_f%d.pt" % fold)
        if os.environ.get("CXR_RESUME") == "1" and os.path.exists(wpath):
            print("skip fold %d (weight exists)" % fold, flush=True)
            continue
        seed_all(2026 + fold)
        tr = np.where(np.array([r["fold"] for r in rows]) != fold)[0]
        va = np.where(np.array([r["fold"] for r in rows]) == fold)[0]
        model = densenet121(weights="IMAGENET1K_V1")
        model.classifier = nn.Linear(model.classifier.in_features, 3)
        model = model.to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS)
        lossf = nn.CrossEntropyLoss(label_smoothing=SMOOTH)
        rng = np.random.RandomState(2026 + fold + 7)
        for ep in range(EPOCHS):
            model.train()
            order = rng.permutation(len(tr))
            tot = 0.0
            for i in range(0, len(tr) - BS + 1, BS):
                b = tr[order[i:i + BS]]
                imgs = X[b].copy()
                flip = rng.random(len(b)) < 0.5
                if flip.any():
                    imgs[flip] = imgs[flip][:, :, ::-1]
                k = rng.uniform(0.88, 1.12, size=(len(b), 1, 1, 1)).astype(np.float32)
                xb = torch.from_numpy(norm(imgs) * k).to(dev)
                opt.zero_grad(set_to_none=True)
                out = model(xb)
                loss = lossf(out, torch.from_numpy(y[b]).to(dev))
                loss.backward()
                opt.step()
                tot += loss.item() * len(b)
            sched.step()
            print("fold %d ep %d loss %.4f" % (fold, ep, tot / len(tr)), flush=True)
        model.eval()
        probs, tg = [], []
        with torch.no_grad():
            for i in range(0, len(va), 32):
                b = va[i:i + 32]
                xb = torch.from_numpy(norm(X[b].copy())).to(dev)
                probs.append(F.softmax(model(xb), 1).cpu().numpy())
                tg.extend(y[b].tolist())
        probs = np.concatenate(probs, 0)
        pred = probs.argmax(1)
        res["folds"]["fold%d" % fold] = {"n": len(va), "val_acc": float((pred == np.array(tg)).mean())}
        print("fold %d val_acc %.4f" % (fold, res["folds"]["fold%d" % fold]["val_acc"]), flush=True)
        torch.save(model.state_dict(), os.path.join(W, "r320_f%d.pt" % fold))
    with open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()