# -*- coding: utf-8 -*-
"""Cross-source transfer: does 'abnormal vs normal' transfer between libraries?

Source A = RSNA (Normal + Lung_Opacity), Source B = Kaggle chest-xray
(Normal + Viral Pneumonia). Train binary abnormal/normal on one source,
test on the other. High cross-source AUC => signal is not purely source style.

  python xfer.py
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


def load_dev(size=160):
    x = np.load(f"{CACHE}\\dev_x.npy")
    t = torch.from_numpy(x.astype(np.float32) / 255.0).unsqueeze(1)
    if t.shape[-1] != size:
        t = torch.nn.functional.interpolate(t, size=(size, size), mode="bilinear",
                                            align_corners=False, antialias=True)
    t = (t - 0.485) / 0.229
    x = t.repeat(1, 3, 1, 1)
    y = np.load(f"{CACHE}\\dev_y.npy")
    names, src = [], []
    link = {}
    with open(os.path.join(MAN, "orig_link.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            link[r["local"]] = r["url"]
    with open(os.path.join(MAN, "dev_folds.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["rep"] != "0":
                continue
            cls = r["class"]
            fn = os.path.basename(r["path"].replace("\\", "/"))
            u = link.get(f"{cls}/{fn}", "")
            if "rsna-pneumonia" in u:
                s = "RSNA"
            elif "chest-xray-pneumonia" in u:
                s = "kaggle_cxr"
            else:
                s = "unknown"
            names.append(f"{cls}/{fn}")
            src.append(s)
    return x, y, np.array(src), names


def train_eval(xtr, ytr, xte, yte, dev, epochs=3, lr=1e-4, batch=64):
    m = densenet121(weights="IMAGENET1K_V1")
    m.classifier = nn.Linear(m.classifier.in_features, 2)
    m = m.to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-4)
    dl = DataLoader(TensorDataset(xtr, ytr), batch_size=batch, shuffle=True)
    for _ in range(epochs):
        m.train()
        for xb, yb in dl:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad()
            loss = nn.functional.cross_entropy(m(xb), yb)
            loss.backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        p = torch.softmax(m(xte.to(dev)), 1)[:, 1].cpu().numpy()
    return p


def auc(y, s):
    pos = y == 1
    npos, nneg = int(pos.sum()), int((~pos).sum())
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def main():
    x, y, src, names = load_dev()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    res = {}
    for cls_abn, src_name in (("Lung_Opacity", "RSNA"), ("Viral Pneumonia", "kaggle_cxr")):
        idx = np.where(((y == 0) & (src == src_name)) | ((y == (1 if cls_abn == "Lung_Opacity" else 2)) & (src == src_name)))[0]
        # binary label: abnormal=1
        b = (y[idx] != 0).astype(np.int64)
        res[src_name] = {"n": len(idx), "n_pos": int(b.sum()), "cls_abn": cls_abn}
        print(src_name, cls_abn, "n", len(idx), "pos", int(b.sum()))

    # cross transfer
    dev_res = {}
    for train_src, test_src in (("RSNA", "kaggle_cxr"), ("kaggle_cxr", "RSNA")):
        abn_cls = 1 if train_src == "RSNA" else 2
        abn_cls_te = 2 if test_src == "kaggle_cxr" else 1
        tr = np.where(((y == 0) | (y == abn_cls)) & (src == train_src))[0]
        te = np.where(((y == 0) | (y == abn_cls_te)) & (src == test_src))[0]
        btr = (y[tr] != 0).astype(np.int64)
        bte = (y[te] != 0).astype(np.int64)
        # source classifier (same source, class vs class) as reference
        p_te = train_eval(x[tr], torch.from_numpy(btr), x[te], torch.from_numpy(bte), dev)
        a = auc(bte, p_te)
        # source-only baseline: train source classifier on train source (abn vs normal) then ask what it predicts on test source ALL images
        dev_res[f"{train_src}->{test_src}"] = {"n_train": len(tr), "n_test": len(te), "auc_abn_vs_norm": round(a, 4)}
        print(f"{train_src}->{test_src}: AUC {a:.4f} (train {len(tr)}, test {len(te)})")

    res["cross"] = dev_res
    res["source_counts"] = {s: int((src == s).sum()) for s in set(src)}
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "xfer.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()