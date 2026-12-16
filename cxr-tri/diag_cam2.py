# -*- coding: utf-8 -*-
"""Quick check: CAM energy vs mask, mask area, corner energy on 100 dev samples."""
import csv
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import densenet121

from cxr_config import WS
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2")
from cxr_config import ORIG
W = os.path.join(WS, "cxr-tri", "experiments", "p6_formal", "weights")
SIZE = 160
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)
dev = torch.device("cuda")
m = densenet121(weights=None)
m.classifier = torch.nn.Linear(m.classifier.in_features, 3)
m.load_state_dict(torch.load(os.path.join(W, "formal_r0_f0.pt"), map_location="cpu", weights_only=True))
m = m.to(dev).eval()


def norm(img):
    x = img.astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(((x - MEAN) / STD).transpose(2, 0, 1)))[None].float().to(dev)


def cam(xb, target):
    feats = []
    h = m.features.register_forward_hook(lambda mod, i, o: feats.append(o))
    x = F.relu(m.features(xb), inplace=False)
    out = m.classifier(torch.flatten(F.adaptive_avg_pool2d(x, (1, 1)), 1))
    h.remove()
    g = torch.autograd.grad(out[0, target], feats[0])[0]
    c = F.relu((g.mean((2, 3), keepdim=True) * feats[0]).sum(1))[0]
    m.zero_grad(set_to_none=True)
    c = F.interpolate(c[None, None], size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0].detach().cpu().numpy()
    if c.max() > 0:
        c = c / c.max()
    return c


rows = [r for r in csv.DictReader(open(os.path.join(MAN, "dev_folds_v2.csv"), newline="", encoding="utf-8"))
        if r["mask_available"] == "1"][:120]
E, B, P, MA, CEN = [], [], [], [], []
for r in rows:
    img = np.asarray(Image.open(r["path"]).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))
    xb = norm(img)
    with torch.no_grad():
        pred = int(m(xb).argmax(1))
    c = cam(xb, pred)
    ocls, obase = r["orig"].split("/")
    mp = os.path.join(ORIG, ocls, "masks", obase + ".png")
    if not os.path.exists(mp):
        continue
    mk = np.asarray(Image.open(mp).convert("L").resize((SIZE, SIZE), Image.BILINEAR)) > 127
    if mk.mean() < 0.05 or mk.mean() > 0.95:
        print("bad mask", mp, mk.mean()); continue
    tot = c.sum() + 1e-9
    E.append(float(c[mk].sum() / tot))
    ring = np.ones((SIZE, SIZE), bool); ring[20:-20, 20:-20] = False
    B.append(float(c[ring].sum() / tot))
    MA.append(float(mk.mean()))
    P.append(bool(mk[int(np.argmax(c) // SIZE), int(np.argmax(c) % SIZE)]))
    ys, xs = np.nonzero(mk)
    cam_y, cam_x = divmod(int(np.argmax(c)), SIZE)
    CEN.append(float(np.hypot(cam_y - ys.mean(), cam_x - xs.mean())))
print("n", len(E))
print("mask area mean %.3f" % np.mean(MA))
print("energy inside lung %.3f  border %.3f" % (np.mean(E), np.mean(B)))
print("pointing game %.3f" % np.mean(P))
print("cam-to-mask centre distance px %.1f (mask radius ~%.0f)" % (np.mean(CEN), np.sqrt(np.mean(MA)) * SIZE / 3.14))
print("DONE")