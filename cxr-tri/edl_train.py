"""W5-6 ② EDL 端到端：DenseNet121 + evidential head，dev 5 折，比较 ECE 与选择性预测。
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
OUTD = os.path.join(WS, "cxr-tri", "experiments", "edl")
os.makedirs(OUTD, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class DS(Dataset):
    def __init__(self, paths, ys, train, size=160):
        self.paths, self.ys, self.train = paths, ys, train
        self.tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                      transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.train and np.random.rand() < 0.5:
            from PIL import ImageOps
            img = ImageOps.mirror(img)
        return self.tf(img), self.ys[i]


class EviNet(nn.Module):
    def __init__(self):
        super().__init__()
        m = densenet121(weights="IMAGENET1K_V1")
        self.f = m.features
        self.head = nn.Linear(1024, 3)

    def forward(self, x):
        h = torch.relu(self.f(x))
        h = nn.functional.adaptive_avg_pool2d(h, (1, 1)).flatten(1)
        return nn.functional.softplus(self.head(h)) + 1.0


def loss_fn(alpha, y, lam):
    S = alpha.sum(1, keepdim=True)
    p = alpha / S
    y1 = nn.functional.one_hot(y, 3).float()
    err = ((y1 - p) ** 2).sum(1).mean()
    at = y1 + (1 - y1) * alpha
    kl = (torch.lgamma(at.sum(1)) - torch.lgamma(torch.tensor(3.0, device=alpha.device))
          - torch.lgamma(at).sum(1)
          + ((at - 1) * (torch.digamma(at) - torch.digamma(at.sum(1, keepdim=True)))).sum(1))
    return err + lam * kl.mean()


def ece(prob, y, bins=10):
    conf = prob.max(1); pred = prob.argmax(1); acc = (pred == y).astype(float)
    e = 0.0
    for b in range(bins):
        m = (conf > b / bins) & (conf <= (b + 1) / bins)
        if m.sum():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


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


def main():
    rows = [r for r in csv.DictReader(open(FOLDS, encoding="utf-8", newline="")) if r["split"] == "dev"]
    paths = [r["path"] for r in rows]
    y = np.array([int(r["label"]) for r in rows])
    fold = np.array([int(r["rep0"]) for r in rows])
    P = np.zeros((len(y), 3))
    U = np.zeros(len(y))

    for k in range(5):
        torch.manual_seed(0)
        net = EviNet().to(DEV)
        tr = fold != k
        va = fold == k
        dtr = DS([p for p, t in zip(paths, tr) if t], y[tr].tolist(), True)
        dl = DataLoader(dtr, batch_size=64, shuffle=True, num_workers=4, drop_last=True)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 10)
        for ep in range(10):
            net.train()
            for x, yy in dl:
                x, yy = x.to(DEV), yy.to(DEV)
                alpha = net(x)
                loss = loss_fn(alpha, yy, 0.05)
                opt.zero_grad(); loss.backward(); opt.step()
            sched.step()
        net.eval()
        dva = DS([p for p, t in zip(paths, va) if t], y[va].tolist(), False)
        dlv = DataLoader(dva, batch_size=128, shuffle=False)
        out = []
        with torch.no_grad():
            for x, _ in dlv:
                out.append(net(x.to(DEV)).cpu().numpy())
        A = np.concatenate(out)
        P[va] = A / A.sum(1, keepdims=True)
        U[va] = 3.0 / A.sum(1)
        print("fold", k, "auc %.4f acc %.4f" % (macro_auc(P[va], y[va]), (P[va].argmax(1) == y[va]).mean()), flush=True)

    pred = P.argmax(1)
    T = np.load(os.path.join(WS, "cxr-tri", "experiments", "distill", "teacher_probs.npy"))
    k90 = int(len(y) * 0.9); k80 = int(len(y) * 0.8)
    o90 = np.argsort(U)[:k90]; o80 = np.argsort(U)[:k80]
    res = {"n": len(y),
           "edl": {"acc": float((pred == y).mean()), "macro_auc": macro_auc(P, y), "ece": ece(P, y),
                   "sel_acc_0.9": float((P[o90].argmax(1) == y[o90]).mean()),
                   "sel_acc_0.8": float((P[o80].argmax(1) == y[o80]).mean())},
           "softmax_baseline": {"acc": float((T.argmax(1) == y).mean()), "ece": ece(T, y)}}
    json.dump(res, open(os.path.join(OUTD, "report_e2e.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()