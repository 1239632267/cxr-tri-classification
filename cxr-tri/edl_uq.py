"""W5-6 ② 证据深度学习（EDL）不确定性对照：
在教师特征（DenseNet121 avgpool 1024 维，dev 5 折 held-out）上训练证据头，
比较 ECE 与选择性预测（risk-coverage）相对 softmax 基线的差异。
"""
import csv
import json
import os

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import densenet121

from cxr_config import WS
FOLDS = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2", "dev_folds_v2.csv")
TEACH_W = os.path.join(WS, "cxr-tri", "experiments", "p6_formal", "weights")
OUTD = os.path.join(WS, "cxr-tri", "experiments", "edl")
os.makedirs(OUTD, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class DS(Dataset):
    def __init__(self, paths, size=160):
        self.paths = paths
        self.tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                      transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


def feats(paths, fold, bs=128):
    X = np.zeros((len(paths), 1024), dtype=np.float32)
    ds = DS(paths)
    for k in range(5):
        m = densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, 3)
        m.load_state_dict(torch.load(os.path.join(TEACH_W, "formal_r0_f%d.pt" % k), map_location="cpu"))
        m = nn.Sequential(m.features, nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
        m.to(DEV).eval()
        idx = np.where(fold == k)[0]
        dl = DataLoader(torch.utils.data.Subset(ds, idx.tolist()), batch_size=bs, num_workers=4)
        out = []
        with torch.no_grad():
            for x in dl:
                out.append(m(x.to(DEV)).cpu().numpy())
        X[idx] = np.concatenate(out)
    return X


class EviHead(nn.Module):
    def __init__(self, d=1024):
        super().__init__()
        self.l = nn.Linear(d, 3)

    def forward(self, x):
        return nn.functional.softplus(self.l(x)) + 1.0


def edl_loss(alpha, y, lam=0.05):
    S = alpha.sum(1, keepdim=True)
    p = alpha / S
    y1 = nn.functional.one_hot(y, 3).float()
    err = ((y1 - p) ** 2).sum(1).mean()
    # KL(Dir(alpha_tilde) || Dir(1))
    at = y1 + (1 - y1) * alpha
    kl = (torch.lgamma(at.sum(1)) - torch.lgamma(torch.tensor(3.0, device=alpha.device))
          - torch.lgamma(at).sum(1) + ((at - 1) * (torch.digamma(at) - torch.digamma(at.sum(1, keepdim=True)))).sum(1))
    return (err + lam * kl.mean()).mean()


def ece(prob, y, bins=10):
    conf = prob.max(1); pred = prob.argmax(1)
    acc = (pred == y).astype(float)
    e = 0.0
    for b in range(bins):
        m = (conf > b / bins) & (conf <= (b + 1) / bins)
        if m.sum():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def selective(prob, y, unc, cov):
    k = int(len(y) * cov)
    order = np.argsort(unc)
    keep = order[:k]
    return float((prob[keep].argmax(1) == y[keep]).mean())


def main():
    rows = [r for r in csv.DictReader(open(FOLDS, encoding="utf-8", newline="")) if r["split"] == "dev"]
    paths = [r["path"] for r in rows]
    y = np.array([int(r["label"]) for r in rows])
    fold = np.array([int(r["rep0"]) for r in rows])

    fpath = os.path.join(OUTD, "feats.npy")
    X = np.load(fpath) if os.path.exists(fpath) else feats(paths, fold)
    np.save(fpath, X)
    T = np.load(os.path.join(WS, "cxr-tri", "experiments", "distill", "teacher_probs.npy"))
    print("baseline softmax:", "acc %.4f" % (T.argmax(1) == y).mean(),
          "ece %.4f" % ece(T, y), flush=True)

    P = np.zeros((len(y), 3))
    U = np.zeros(len(y))
    for k in range(5):
        tr, va = fold != k, fold == k
        head = EviHead().to(DEV)
        opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-4)
        Xt = torch.from_numpy(X[tr]).to(DEV)
        yt = torch.from_numpy(y[tr]).to(DEV)
        for ep in range(200):
            opt.zero_grad()
            loss = edl_loss(head(Xt), yt)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            alpha = head(torch.from_numpy(X[va]).to(DEV))
        S = alpha.sum(1, keepdim=True)
        P[va] = (alpha / S).cpu().numpy()
        U[va] = (3.0 / S).squeeze(1).cpu().numpy()
    print("edl acc %.4f ece %.4f" % ((P.argmax(1) == y).mean(), ece(P, y)), flush=True)

    res = {
        "n": len(y),
        "softmax": {"acc": float((T.argmax(1) == y).mean()), "ece": ece(T, y),
                    "sel_acc_0.9": selective(T, y, 1 - T.max(1), 0.9),
                    "sel_acc_0.8": selective(T, y, 1 - T.max(1), 0.8)},
        "edl": {"acc": float((P.argmax(1) == y).mean()), "ece": ece(P, y),
                "sel_acc_0.9": selective(P, y, U, 0.9),
                "sel_acc_0.8": selective(P, y, U, 0.8),
                "mean_uncertainty": float(U.mean())},
    }
    json.dump(res, open(os.path.join(OUTD, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()