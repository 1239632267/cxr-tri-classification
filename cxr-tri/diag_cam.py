# -*- coding: utf-8 -*-
"""Diagnose Grad-CAM implementations: clone-hook vs non-inplace forward."""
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
OUT = os.path.join(WS, "cxr-tri", "experiments", "mechanism")
SIZE = 160
MEAN = np.array([0.485, 0.456, 0.406], np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], np.float32).reshape(1, 1, 3)

device = torch.device("cuda")
m = densenet121(weights=None)
m.classifier = torch.nn.Linear(m.classifier.in_features, 3)
m.load_state_dict(torch.load(os.path.join(W, "formal_r0_f0.pt"), map_location="cpu", weights_only=True))
m = m.to(device).eval()


def norm(img):
    x = img.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))[None].float().to(device)


def cam_clone(xb, target):
    acts = []

    def fh(mod, i, o):
        c = o.clone()
        acts.append(c)
        return c

    h = m.features.register_forward_hook(fh)
    out = m(xb)
    h.remove()
    g = torch.autograd.grad(out[0, target], acts[0])[0]
    a = acts[0]
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1))[0]
    m.zero_grad(set_to_none=True)
    return cam


def cam_clean(xb, target):
    feats = []

    def fh(mod, i, o):
        feats.append(o)

    h = m.features.register_forward_hook(fh)
    x = F.relu(m.features(xb), inplace=False)
    out = m.classifier(torch.flatten(F.adaptive_avg_pool2d(x, (1, 1)), 1))
    h.remove()
    g = torch.autograd.grad(out[0, target], feats[0])[0]
    a = feats[0]
    w = g.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(1))[0]
    m.zero_grad(set_to_none=True)
    return cam


def up(cam):
    c = F.interpolate(cam[None, None], size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0]
    c = c - c.min()
    if c.max() > 0:
        c = c / c.max()
    return c.detach().cpu().numpy()


rows = [r for r in csv.DictReader(open(os.path.join(MAN, "dev_folds_v2.csv"), newline="", encoding="utf-8"))
        if r["mask_available"] == "1"][:20]
print("rows", len(rows))
same = 0
tiles = []
for r in rows:
    img = np.asarray(Image.open(r["path"]).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))
    xb = norm(img)
    with torch.no_grad():
        pred = int(m(xb).argmax(1))
    ca = up(cam_clone(xb, pred))
    cb = up(cam_clean(xb, pred))
    ocls, obase = r["orig"].split("/")
    mp = os.path.join(ORIG, ocls, "masks", obase + ".png")
    if not os.path.exists(mp):
        print("no mask", mp); continue
    mask = np.asarray(Image.open(mp).convert("L").resize((SIZE, SIZE), Image.BILINEAR)) > 127
    pa = mask[int(np.argmax(ca) // SIZE), int(np.argmax(ca) % SIZE)]
    pb = mask[int(np.argmax(cb) // SIZE), int(np.argmax(cb) % SIZE)]
    same += int(pa == pb)
    corr = float(np.corrcoef(ca.ravel(), cb.ravel())[0, 1])
    print("%-40s pred=%d clone_hit=%s clean_hit=%s corr=%.3f  sumA=%.1f sumB=%.1f"
          % (os.path.basename(r["path"]), pred, pa, pb, corr, ca.sum(), cb.sum()))
    # build a tile: image | camA | camB (3 in a row)
    base = img.astype(np.float32)
    def overlay(c):
        cmap = np.zeros((SIZE, SIZE, 3), np.float32)
        cmap[..., 0] = c
        cmap[..., 1] = np.clip(1 - c, 0, 1) * 0.2
        return np.clip(base * 0.55 + cmap * 255 * 0.65, 0, 255).astype(np.uint8)
    tiles.append(np.concatenate([img, overlay(ca), overlay(cb)], axis=1))

if tiles:
    Image.fromarray(np.concatenate(tiles, axis=0)).save(os.path.join(OUT, "cam_diag.png"))
    print("agree", same, "/", len(tiles))
print("DONE")
