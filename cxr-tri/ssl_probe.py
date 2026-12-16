"""W5-6 鈶?鎺㈤拡锛歋imCLR 琛ㄥ緛 vs 闅忔満鍒濆鍖?vs 鏈夌洃鐫ｄ粠闆惰缁冿紙ResNet18锛宒ev 5 鎶橈級銆?浜х墿 cxr-tri/experiments/ssl/ssl_probe.json
"""
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet18

from cxr_config import WS
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2", "manifest_v2.csv")
FOLDS = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2", "dev_folds_v2.csv")
OUTD = os.path.join(WS, "cxr-tri", "experiments", "ssl")
ENC = os.path.join(OUTD, "ssl_encoder.pt")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


def load_rows(p, split=None):
    rows = list(csv.DictReader(open(p, encoding="utf-8", newline="")))
    if split:
        rows = [r for r in rows if r["split"] == split]
    return rows


class ImgDS(Dataset):
    def __init__(self, paths, ys, train, size=160):
        self.paths, self.ys = paths, ys
        self.train = train
        self.size = size
        self.tf = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.train and np.random.rand() < 0.5:
            from PIL import ImageOps
            img = ImageOps.mirror(img)
        return self.tf(img), self.ys[i]


def backbone(state=None):
    m = nn.Sequential(*list(resnet18(weights=None).children())[:-1])
    if state is not None:
        m.load_state_dict(state)
    return m


def features(bb, ds, bs=128):
    bb.eval()
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4)
    fs, ys = [], []
    with torch.no_grad():
        for x, y in dl:
            h = bb(x.to(DEV)).flatten(1)
            fs.append(h.cpu())
            ys.append(y)
    return torch.cat(fs), torch.cat(ys)


def linear_probe(Xtr, ytr, Xva, yva, epochs=200):
    torch.manual_seed(0)
    head = nn.Linear(Xtr.size(1), 3).to(DEV)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2, weight_decay=1e-4)
    Xtr, ytr = Xtr.to(DEV), ytr.to(DEV)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(head(Xtr), ytr)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return torch.softmax(head(Xva.to(DEV)), 1).cpu().numpy()


def supervised_fold(rows, tr, va, size=160, epochs=10, bs=64):
    torch.manual_seed(0)
    bb = backbone().to(DEV)
    head = nn.Linear(512, 3).to(DEV)
    opt = torch.optim.AdamW(list(bb.parameters()) + list(head.parameters()), lr=1e-4)
    dstr = ImgDS([r["path"] for r in tr], [int(r["label"]) for r in tr], True, size)
    dsva = ImgDS([r["path"] for r in va], [int(r["label"]) for r in va], False, size)
    dl = DataLoader(dstr, batch_size=bs, shuffle=True, num_workers=4, drop_last=True)
    for _ in range(epochs):
        bb.train(); head.train()
        for x, y in dl:
            x, y = x.to(DEV), y.to(DEV)
            logit = head(bb(x).flatten(1))
            loss = nn.functional.cross_entropy(logit, y, label_smoothing=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
    bb.eval(); head.eval()
    dlv = DataLoader(dsva, batch_size=128, shuffle=False)
    probs, ys = [], []
    with torch.no_grad():
        for x, y in dlv:
            probs.append(torch.softmax(head(bb(x.to(DEV)).flatten(1)), 1).cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def macro_auc(P, y):
    from itertools import combinations
    aucs = []
    for a, b in combinations(range(3), 2):
        m = np.isin(y, [a, b])
        s = P[m][:, a] - P[m][:, b]
        lab = (y[m] == a).astype(int)
        n1 = lab.sum(); n0 = len(lab) - n1
        if n1 == 0 or n0 == 0:
            continue
        order = np.argsort(s)
        ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
        aucs.append((ranks[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(aucs))


def report(name, P, y):
    pred = P.argmax(1)
    rec = [float((pred[y == c] == c).mean()) for c in range(3)]
    f1s = []
    for c in range(3):
        tp = ((pred == c) & (y == c)).sum()
        fp = ((pred == c) & (y != c)).sum()
        fn = ((pred != c) & (y == c)).sum()
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    return {"name": name, "n": int(len(y)), "macro_auc": macro_auc(P, y),
            "accuracy": float((pred == y).mean()), "macro_f1": float(np.mean(f1s)),
            "per_class_recall": rec}


def main():
    dev = load_rows(FOLDS, "dev")
    paths = [r["path"] for r in dev]
    ys = [int(r["label"]) for r in dev]
    fold = np.array([int(r["rep0"]) for r in dev])

    enc_state = torch.load(ENC, map_location="cpu", weights_only=True)
    res = {"n": len(dev), "results": []}

    for name, state in [("ssl_simclr", enc_state), ("random_init", None)]:
        bb = backbone(state).to(DEV)
        ds = ImgDS(paths, ys, False)
        X, y = features(bb, ds)
        P = np.zeros((len(y), 3))
        for k in range(5):
            tr = fold != k
            va = ~tr
            P[va] = linear_probe(X[tr], y[tr], X[va], y[va])
        res["results"].append(report(name, P, y.numpy()))
        print(name, json.dumps(res["results"][-1], ensure_ascii=False), flush=True)

    # 鏈夌洃鐫ｄ粠闆惰缁?    P = np.zeros((len(ys), 3))
    yall = np.array(ys)
    t0 = time.time()
    for k in range(5):
        tr = [r for r, f in zip(dev, fold) if f != k]
        va = [r for r, f in zip(dev, fold) if f == k]
        p, yy = supervised_fold(dev, tr, va)
        P[fold == k] = p
        print("sup fold", k, "auc", macro_auc(p, yy), "elapsed", int(time.time() - t0), flush=True)
    res["results"].append(report("supervised_scratch", P, yall))

    json.dump(res, open(os.path.join(OUTD, "ssl_probe.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

