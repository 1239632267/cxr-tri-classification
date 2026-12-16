"""EDL diagnostic: train/val accuracy and ECE under different regularization."""
import csv
import os

import numpy as np
import torch
import torch.nn as nn

from cxr_config import WS
OUTD = os.path.join(WS, "cxr-tri", "experiments", "edl")
FOLDS = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2", "dev_folds_v2.csv")


def ece(prob, y, bins=10):
    conf = prob.max(1)
    pred = prob.argmax(1)
    acc = (pred == y).astype(float)
    e = 0.0
    for b in range(bins):
        m = (conf > b / bins) & (conf <= (b + 1) / bins)
        if m.sum():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


class EviHead(nn.Module):
    def __init__(self, d=1024):
        super().__init__()
        self.l = nn.Sequential(nn.Dropout(0.4), nn.Linear(d, 3))

    def forward(self, x):
        return nn.functional.softplus(self.l(x)) + 1.0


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


def main():
    X = np.load(os.path.join(OUTD, "feats.npy"))
    rows = [r for r in csv.DictReader(open(FOLDS, encoding="utf-8", newline="")) if r["split"] == "dev"]
    y = np.array([int(r["label"]) for r in rows])
    fold = np.array([int(r["rep0"]) for r in rows])
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    for lam in [0.01, 0.05]:
        head = EviHead().to(dev)
        opt = torch.optim.Adam(head.parameters(), lr=1e-3, weight_decay=1e-2)
        tr, va = fold != 0, fold == 0
        Xt, yt = torch.from_numpy(X[tr]).to(dev), torch.from_numpy(y[tr]).to(dev)
        for ep in range(300):
            head.train()
            opt.zero_grad()
            loss = loss_fn(head(Xt), yt, lam)
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            at = head(Xt)
            av = head(torch.from_numpy(X[va]).to(dev))
            Pt = (at / at.sum(1, keepdim=True)).cpu().numpy()
            Pv = (av / av.sum(1, keepdim=True)).cpu().numpy()
        print("lam %.2f train_acc %.4f val_acc %.4f val_ece %.4f alpha_mean %.2f" % (
            lam, (Pt.argmax(1) == y[tr]).mean(), (Pv.argmax(1) == y[va]).mean(),
            ece(Pv, y[va]), av.mean(1).cpu().numpy().mean()), flush=True)


if __name__ == "__main__":
    main()