"""EDL diag v2: features from ONE fixed backbone (formal_r0_f0) for all dev samples."""
import csv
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
W0 = os.path.join(WS, "cxr-tri", "experiments", "p6_formal", "weights", "formal_r0_f0.pt")
OUTD = os.path.join(WS, "cxr-tri", "experiments", "edl")
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class DS(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.tf = transforms.Compose([transforms.Resize((160, 160)), transforms.ToTensor(),
                                      transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


def ece(prob, y, bins=10):
    conf = prob.max(1); pred = prob.argmax(1); acc = (pred == y).astype(float)
    e = 0.0
    for b in range(bins):
        m = (conf > b / bins) & (conf <= (b + 1) / bins)
        if m.sum():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def main():
    rows = [r for r in csv.DictReader(open(FOLDS, encoding="utf-8", newline="")) if r["split"] == "dev"]
    paths = [r["path"] for r in rows]
    y = np.array([int(r["label"]) for r in rows])
    fold = np.array([int(r["rep0"]) for r in rows])
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    m = densenet121(weights=None)
    m.classifier = nn.Linear(m.classifier.in_features, 3)
    m.load_state_dict(torch.load(W0, map_location="cpu"))
    m = nn.Sequential(m.features, nn.ReLU(inplace=True), nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten())
    m.to(dev).eval()
    X = []
    dl = DataLoader(DS(paths), batch_size=128, num_workers=4)
    with torch.no_grad():
        for x in dl:
            X.append(m(x.to(dev)).cpu().numpy())
    X = np.concatenate(X)

    tr, va = fold != 0, fold == 0
    Xt, yt = torch.from_numpy(X[tr]).to(dev), torch.from_numpy(y[tr]).to(dev)

    # softmax probe
    head = nn.Linear(1024, 3).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=1e-3)
    for _ in range(200):
        opt.zero_grad()
        nn.functional.cross_entropy(head(Xt), yt).backward()
        opt.step()
    head.eval()
    with torch.no_grad():
        Pv = torch.softmax(head(torch.from_numpy(X[va]).to(dev)), 1).cpu().numpy()
    print("softmax probe val_acc %.4f ece %.4f" % ((Pv.argmax(1) == y[va]).mean(), ece(Pv, y[va])), flush=True)

    # EDL head
    for lam in [0.01, 0.05]:
        h = nn.Sequential(nn.Dropout(0.4), nn.Linear(1024, 3)).to(dev)
        opt = torch.optim.Adam(h.parameters(), lr=1e-3, weight_decay=1e-2)
        for _ in range(300):
            h.train()
            opt.zero_grad()
            a = nn.functional.softplus(h(Xt)) + 1.0
            loss = ((nn.functional.one_hot(yt, 3).float() - a / a.sum(1, keepdim=True)) ** 2).sum(1).mean()
            loss.backward()
            opt.step()
        h.eval()
        with torch.no_grad():
            a = nn.functional.softplus(h(torch.from_numpy(X[va]).to(dev))) + 1.0
            Pv = (a / a.sum(1, keepdim=True)).cpu().numpy()
        print("edl lam %.2f val_acc %.4f ece %.4f" % (lam, (Pv.argmax(1) == y[va]).mean(), ece(Pv, y[va])), flush=True)


if __name__ == "__main__":
    main()