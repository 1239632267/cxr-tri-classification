"""W5-6 ① 域内自监督对照：SimCLR 预训练（dev+calib，不含 test），ResNet18 编码器。
产物 cxr-tri/experiments/ssl/ssl_encoder.pt 与 ssl_pretrain.json
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import resnet18

from cxr_config import WS
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2", "manifest_v2.csv")
OUTD = os.path.join(WS, "cxr-tri", "experiments", "ssl")
os.makedirs(OUTD, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"


class PairView(Dataset):
    def __init__(self, paths, size=160):
        self.paths = paths
        self.tf = transforms.Compose([
            transforms.RandomResizedCrop(size, scale=(0.5, 1.0), ratio=(0.8, 1.25)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.RandomApply([transforms.ColorJitter(0.3, 0.3, 0.1, 0.05)], p=0.6),
            transforms.RandomApply([transforms.GaussianBlur(3, sigma=(0.1, 1.5))], p=0.4),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return self.tf(img), self.tf(img)


class Enc(nn.Module):
    def __init__(self):
        super().__init__()
        m = resnet18(weights=None)
        self.backbone = nn.Sequential(*list(m.children())[:-1])
        self.proj = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 128))

    def forward(self, x):
        h = self.backbone(x).flatten(1)
        return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=96)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=os.path.join(OUTD, "ssl_encoder.pt"))
    a = ap.parse_args()

    rows = [r for r in csv.DictReader(open(MAN, encoding="utf-8", newline=""))]
    paths = [r["path"] for r in rows if r["split"] in ("dev", "calib")]
    print("unlabeled n =", len(paths), "device =", DEV, flush=True)

    ds = PairView(paths)
    dl = DataLoader(ds, batch_size=a.bs, shuffle=True, num_workers=4, drop_last=True,
                    pin_memory=True, persistent_workers=True)
    enc = Enc().to(DEV)
    proj = enc.proj
    opt = torch.optim.AdamW(enc.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    scaler = torch.amp.GradScaler("cuda")

    def loss_fn(f1, f2, t=0.2):
        z = torch.cat([f1, f2], dim=0)
        z = F.normalize(z, dim=1)
        sim = z @ z.t() / t
        n = f1.size(0)
        sim.fill_diagonal_(-1e4)
        labels = torch.cat([torch.arange(n) + n, torch.arange(n)]).to(z.device)
        return F.cross_entropy(sim, labels)

    t0 = time.time()
    for ep in range(a.epochs):
        enc.train()
        tot, nb = 0.0, 0
        for x1, x2 in dl:
            x1, x2 = x1.to(DEV, non_blocking=True), x2.to(DEV, non_blocking=True)
            with torch.amp.autocast("cuda"):
                h1 = enc.backbone(x1).flatten(1)
                h2 = enc.backbone(x2).flatten(1)
                f1 = enc.proj(h1)
                f2 = enc.proj(h2)
                loss = loss_fn(f1, f2)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tot += loss.item()
            nb += 1
        sched.step()
        if ep % 5 == 0 or ep == a.epochs - 1 or a.smoke:
            print("ep %d/%d loss %.4f elapsed %.0fs" % (ep, a.epochs, tot / max(nb, 1), time.time() - t0), flush=True)
        if a.smoke:
            break

    torch.save(enc.backbone.state_dict(), a.out)
    json.dump({"epochs": a.epochs, "bs": a.bs, "n": len(paths), "device": DEV,
               "final_loss": tot / max(nb, 1)},
              open(os.path.join(OUTD, "ssl_pretrain.json"), "w"), indent=2)
    print("saved", a.out, flush=True)


if __name__ == "__main__":
    main()