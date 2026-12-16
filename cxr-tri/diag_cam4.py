# -*- coding: utf-8 -*-
"""Where does the CAM peak? Cell histogram + energy concentration on 120 dev images."""
import csv
import os
from collections import Counter

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import densenet121

from cxr_config import WS
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2")
W = os.path.join(WS, "cxr-tri", "experiments", "p6_formal", "weights")
SIZE = 160
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)
dev = torch.device("cuda")
m = densenet121(weights=None)
m.classifier = torch.nn.Linear(m.classifier.in_features, 3)
m.load_state_dict(torch.load(os.path.join(W, "formal_r0_f0.pt"), map_location="cpu", weights_only=True))
m = m.to(dev).eval()

rows = [r for r in csv.DictReader(open(os.path.join(MAN, "dev_folds_v2.csv"), newline="", encoding="utf-8"))][:150]
hist = Counter(); top5 = []
for r in rows:
    img = np.asarray(Image.open(r["path"]).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))
    x = img.astype(np.float32) / 255.0
    xb = torch.from_numpy(np.ascontiguousarray(((x - MEAN) / STD).transpose(2, 0, 1)))[None].float().to(dev)
    feats = []
    h = m.features.register_forward_hook(lambda mod, i, o: feats.append(o))
    xx = F.relu(m.features(xb), inplace=False)
    out = m.classifier(torch.flatten(F.adaptive_avg_pool2d(xx, (1, 1)), 1))
    h.remove()
    with torch.no_grad():
        pred = int(out.argmax(1))
    g = torch.autograd.grad(out[0, pred], feats[0])[0]
    w = g.mean((2, 3), keepdim=True)
    c = F.relu((w * feats[0]).sum(1))[0]
    m.zero_grad(set_to_none=True)
    c = c.detach().cpu().numpy()
    if c.sum() <= 0:
        hist[(-1, -1)] += 1; continue
    iy, ix = np.unravel_index(int(np.argmax(c)), c.shape)
    hist[(int(iy), int(ix))] += 1
    cc = c / c.sum()
    top5.append(float(np.sort(cc.ravel())[-5:].sum()))

print("peak cell histogram (5x5):")
for iy in range(5):
    print(" ".join("%3d" % hist[(iy, ix)] for ix in range(5)))
print("energy in top-5 of 25 cells: %.2f" % np.mean(top5))
print("DONE")
