"""Localisation probe for the 320px / denseblock3 model, same protocol as
mechanism_probe.py so the numbers are directly comparable:

  - Grad-CAM of the predicted class from features.denseblock3 (10x10 at 320)
  - CAM energy fraction inside the official lung mask / 20px border ring
  - pointing game: CAM argmax inside the lung mask
  - deletion curves: mask the top-k CAM cells (8x8 grid, 10 steps) vs random

Writes cxr-tri/experiments/r320/probe.json
"""
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import densenet121

from cxr_config import WS
EXP = os.path.join(WS, "cxr-tri", "experiments", "r320")
FOLDS = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2", "dev_folds_v2.csv")
from cxr_config import ORIG as MASKS
W = os.path.join(EXP, "weights")
SIZE = 160
PROBE = 160          # mask comparison resolution (same as the 160px probe)
CLASSES = ["Normal", "Lung_Opacity", "Viral"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def norm_batch(imgs):
    x = np.stack([np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32) / 255.0 for im in imgs])
    return torch.from_numpy(((x - MEAN) / STD).transpose(0, 3, 1, 2)).float()


def mask_index():
    idx = {}
    base = os.path.join(MASKS)
    for cls in os.listdir(base):
        d = os.path.join(base, cls, "masks")
        if not os.path.isdir(d):
            continue
        for fn in os.listdir(d):
            if fn.lower().endswith(".png"):
                idx.setdefault(fn[:-4].lower(), os.path.join(d, fn))
    return idx


def load_mask(rel, idx, orig=""):
    stem = os.path.splitext(os.path.basename(orig or rel))[0].lower()
    p = idx.get(stem)
    if not p:
        return None
    m = Image.open(p).convert("L").resize((PROBE, PROBE), Image.NEAREST)
    return np.asarray(m) > 127


def cam_for(model, xb, target):
    acts = []
    h = model.features.norm5.register_forward_hook(lambda m, i, o: acts.append(o))
    out = model(xb)
    h.remove()
    a = acts[0]
    a.retain_grad()
    model.zero_grad(set_to_none=True)
    out[0, target].backward()
    grads = a.grad
    w = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a.detach()).sum(dim=1))[0]
    cam = F.interpolate(cam[None, None], size=(PROBE, PROBE), mode="bilinear", align_corners=False)[0, 0]
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam.detach().cpu().numpy()


def deletion_curve(model, img, cam, target, grid=8, steps=10):
    cam_small = F.adaptive_avg_pool2d(torch.from_numpy(cam)[None, None], grid)[0, 0].numpy()
    order = np.argsort(-cam_small.ravel())
    rng = np.random.RandomState((int(np.asarray(img).sum()) + int(cam.sum() * 1e6)) % 1000003)
    rand_order = rng.permutation(grid * grid)
    base = np.asarray(img.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32)
    cw = SIZE // grid
    batch, meta = [], []
    for tag, order_use in (("cam", order), ("rand", rand_order)):
        for k in range(steps):
            arr = base.copy()
            for cell in order_use[: k + 1]:
                r, c = divmod(int(cell), grid)
                arr[r * cw:(r + 1) * cw, c * cw:(c + 1) * cw] = 0.0
            batch.append(((arr / 255.0 - MEAN) / STD).transpose(2, 0, 1))
            meta.append(tag)
    xb = torch.from_numpy(np.stack(batch)).float().to(next(model.parameters()).device).to(next(model.parameters()).device)
    with torch.no_grad():
        probs = F.softmax(model(xb), dim=1)[:, target].detach().cpu().numpy()
    probs_cam = [float(p) for p, t in zip(probs, meta) if t == "cam"]
    probs_rand = [float(p) for p, t in zip(probs, meta) if t == "rand"]
    x = np.linspace(0, 1, steps)
    auc_c = float(np.trapz(probs_cam, x))
    auc_r = float(np.trapz(probs_rand, x))
    return probs_cam, probs_rand, auc_c, auc_r


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", dev, flush=True)
    rows = []
    with open(FOLDS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["mask_available"] == "1":
                r["label"] = int(r["label"])
                r["fold"] = int(r["rep0"])
                rows.append(r)
    idx = mask_index()
    print("rows", len(rows), "mask index", len(idx), flush=True)
    models = {}
    energy, border, hits, n = [], [], 0, 0
    dc, dr, fc, fr = [], [], [], []
    per = {c: {"n": 0, "del_cam": [], "del_rand": [], "hit": 0, "energy": []} for c in range(3)}
    for i, r in enumerate(rows):
        m = load_mask(r["path"], idx, r.get("orig", ""))
        if m is None:
            continue
        fold = r["fold"]
        if fold not in models:
            mm = densenet121(weights=None)
            mm.classifier = torch.nn.Linear(mm.classifier.in_features, 3)
            mm.load_state_dict(torch.load(os.path.join(WS, "cxr-tri", "experiments", "p6_formal", "weights", "formal_r0_f%d.pt" % fold), map_location="cpu", weights_only=True))
            mm.to(dev).eval()
            models[fold] = mm
        model = models[fold]
        img = Image.open(r["path"]).convert("RGB")
        xb = norm_batch([img]).to(dev)
        with torch.no_grad():
            pred = int(F.softmax(model(xb), 1).argmax(1))
        cam = cam_for(model, xb, pred)
        lung = m.astype(np.float32)
        ring = np.zeros_like(lung)
        ring[20:PROBE - 20, 20:PROBE - 20] = 1
        ring = 1 - ring
        tot = cam.sum() + 1e-9
        energy.append(float(cam[lung > 0].sum() / tot))
        border.append(float(cam[ring > 0].sum() / tot))
        yy, xx = divmod(int(np.argmax(cam)), PROBE)
        ok = bool(m[yy, xx])
        hits += int(ok)
        per[r["label"]]["n"] += 1
        per[r["label"]]["hit"] += int(ok)
        per[r["label"]]["energy"].append(energy[-1])
        pc, pr, ac, ar = deletion_curve(model, img, cam, pred)
        dc.append(ac); dr.append(ar); fc.append(pc[-1]); fr.append(pr[-1])
        per[r["label"]]["del_cam"].append(ac); per[r["label"]]["del_rand"].append(ar)
        n += 1
        if n % 100 == 0:
            print("probe", n, "energy", round(float(np.mean(energy)), 4), flush=True)
    out = {
        "n": n,
        "cam_energy_inside_lung_mean": float(np.mean(energy)),
        "cam_energy_border_mean": float(np.mean(border)),
        "pointing_game_accuracy": hits / max(1, n),
        "deletion_auc_cam_mean": float(np.mean(dc)),
        "deletion_auc_random_mean": float(np.mean(dr)),
        "deletion_final_prob_cam": float(np.mean(fc)),
        "deletion_final_prob_random": float(np.mean(fr)),
        "per_class": {CLASSES[c]: {"n": v["n"], "energy_inside_lung": float(np.mean(v["energy"])),
                                   "pointing": v["hit"] / max(1, v["n"]),
                                   "deletion_cam": float(np.mean(v["del_cam"])),
                                   "deletion_random": float(np.mean(v["del_rand"]))}
                      for c, v in per.items()},
        "feature_layer": "features.norm5 (5x5 @160)", "input": 160,
    }
    with open(os.path.join(EXP, "probe_base160.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(json.dumps(out, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
