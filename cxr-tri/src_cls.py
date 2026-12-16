# -*- coding: utf-8 -*-
"""Source fingerprint test: can a model tell RSNA from Kaggle-CXR using
Normal images only (same class, different library)? High AUC => images carry
a strong source signature independent of pathology.

  python src_cls.py
"""
import csv
import json
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.models import densenet121

from cxr_config import WS
CACHE = WS + r"\cxr-tri\cache"
MAN = WS + r"\cxr-tri\manifests"
OUT = WS + r"\cxr-tri\experiments"


def load():
    x = np.load(f"{CACHE}\\dev_x.npy")
    t = torch.from_numpy(x.astype(np.float32) / 255.0).unsqueeze(1)
    t = torch.nn.functional.interpolate(t, size=(160, 160), mode="bilinear",
                                        align_corners=False, antialias=True)
    x = t.repeat(1, 3, 1, 1)
    y = np.load(f"{CACHE}\\dev_y.npy")
    link = {}
    with open(os.path.join(MAN, "orig_link.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            link[r["local"]] = r["url"]
    names = []
    with open(os.path.join(MAN, "dev_folds.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["rep"] == "0":
                names.append(f"{r['class']}/{os.path.basename(r['path'].replace(chr(92), '/'))}")
    return x, y, link, names


def auc(y, s):
    pos = y == 1
    npos, nneg = int(pos.sum()), int((~pos).sum())
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def main():
    x, y, link, names = load()
    idx, lab = [], []
    for i, n in enumerate(names):
        if y[i] != 0:
            continue
        u = link.get(n, "")
        if "rsna-pneumonia" in u:
            idx.append(i); lab.append(1)
        elif "chest-xray-pneumonia" in u:
            idx.append(i); lab.append(0)
    idx = np.array(idx); lab = np.array(lab)
    print("Normal images with known source:", len(idx), "RSNA", int(lab.sum()),
          "kaggle", int((lab == 0).sum()))
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(idx))
    aucs = []
    for k in range(5):
        te = perm[k::5]
        tr = np.setdiff1d(perm, te)
        m = densenet121(weights="IMAGENET1K_V1")
        m.classifier = nn.Linear(m.classifier.in_features, 2)
        m = m.to(dev)
        opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4)
        dl = DataLoader(TensorDataset(x[idx[tr]], torch.from_numpy(lab[tr])), batch_size=64, shuffle=True)
        for _ in range(3):
            m.train()
            for xb, yb in dl:
                xb, yb = xb.to(dev), yb.to(dev)
                opt.zero_grad(); loss = nn.functional.cross_entropy(m(xb), yb)
                loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            p = torch.softmax(m(x[idx[te]].to(dev)), 1)[:, 1].cpu().numpy()
        a = auc(lab[te], p)
        aucs.append(a)
        print(f"fold{k} source-AUC {a:.4f}", flush=True)
    res = {"n": int(len(idx)), "n_rsna": int(lab.sum()), "n_chestxray": int((lab == 0).sum()),
           "source_auc_mean": round(float(np.mean(aucs)), 4),
           "source_auc_std": round(float(np.std(aucs)), 4),
           "folds": [round(a, 4) for a in aucs]}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "src_cls.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()