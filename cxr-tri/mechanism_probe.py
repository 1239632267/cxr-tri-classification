# -*- coding: utf-8 -*-
"""Mechanism addendum (dev-only): Grad-CAM localisation statistics + deletion curves.

Per dev image (frozen_v2, 2,431) the rep0 fold model that did not train on it is used:
  - Grad-CAM of the predicted class at 160x160 (5x5 feature map, upsampled)
  - CAM energy fraction inside the official lung mask / inside the 20px border ring
  - pointing game: CAM argmax inside lung mask
  - deletion curves: mask the top-k CAM cells (8x8 grid) step by step vs a random order,
    tracking p(predicted class); deletion AUC (mean prob over steps) lower = more faithful

Outputs -> cxr-tri/experiments/mechanism/{cam_stats.json, deletion.json, summary.json}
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
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2")
from cxr_config import ORIG
W = os.path.join(WS, "cxr-tri", "experiments", "p6_formal", "weights")
OUT = os.path.join(WS, "cxr-tri", "experiments", "mechanism")
os.makedirs(OUT, exist_ok=True)

SIZE = 160
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)
CLS = ["Normal", "Lung_Opacity", "Viral"]


def norm_batch(imgs):
    x = imgs.astype(np.float32) / 255.0
    x = (x - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2))).float()


def mask_index():
    idx = {}
    for cls in ["Normal", "Lung_Opacity", "Viral Pneumonia"]:
        d = os.path.join(ORIG, cls, "masks")
        for fn in os.listdir(d):
            idx[(cls.lower(), os.path.splitext(fn)[0].lower())] = os.path.join(d, fn)
    return idx


def cam_for(model, xb, target):
    acts = []

    def fh(m, i, o):
        c = o.clone()
        acts.append(c)
        return c

    h1 = model.features.register_forward_hook(fh)
    out = model(xb)
    h1.remove()
    grads = torch.autograd.grad(out[0, target], acts[0])[0]
    a = acts[0]
    w = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(dim=1))[0]
    model.zero_grad(set_to_none=True)
    cam = F.interpolate(cam[None, None], size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0]
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam.detach().cpu().numpy()


def deletion_curve(model, img, cam, target, grid=8, steps=10):
    cell = SIZE // grid
    cam_small = F.adaptive_avg_pool2d(torch.from_numpy(cam)[None, None], grid)[0, 0].numpy()
    order = np.argsort(-cam_small.ravel())
    rng = np.random.RandomState((int(img.sum()) + int(cam.sum() * 1e6)) % 1000003)
    rand = rng.permutation(grid * grid)
    base = img.copy()
    probs_cam, probs_rand = [], []
    for step in range(steps + 1):
        masked = base.copy()
        if step > 0:
            for rank in order[:int(round(step / steps * grid * grid))]:
                r, c = divmod(int(rank), grid)
                masked[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = 0
        xb = norm_batch(masked[None]).to(next(model.parameters()).device)
        with torch.no_grad():
            probs_cam.append(float(F.softmax(model(xb), dim=1)[0, target]))
    for step in range(steps + 1):
        masked = base.copy()
        if step > 0:
            for rank in rand[:int(round(step / steps * grid * grid))]:
                r, c = divmod(int(rank), grid)
                masked[r * cell:(r + 1) * cell, c * cell:(c + 1) * cell] = 0
        xb = norm_batch(masked[None]).to(next(model.parameters()).device)
        with torch.no_grad():
            probs_rand.append(float(F.softmax(model(xb), dim=1)[0, target]))
    return probs_cam, probs_rand


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = list(csv.DictReader(open(os.path.join(MAN, "dev_folds_v2.csv"), newline="", encoding="utf-8")))
    midx = mask_index()
    models = {}
    for k in range(5):
        m = densenet121(weights=None)
        m.classifier = torch.nn.Linear(m.classifier.in_features, 3)
        m.load_state_dict(torch.load(os.path.join(W, "formal_r0_f%d.pt" % k), map_location=device,
                                     weights_only=True))
        m.to(device).eval()
        models[k] = m

    cam_energy_lung, cam_energy_border, hit, maskable = [], [], [], 0
    del_cam_auc, del_rand_auc, del_cam_final, del_rand_final = [], [], [], []
    per_class = {c: {"n": 0, "del_cam": [], "del_rand": [], "hit": 0, "energy": []} for c in range(3)}

    for i, r in enumerate(rows):
        img = np.asarray(Image.open(r["path"]).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))
        k = int(r["rep0"]); y = int(r["label"])
        model = models[k]
        xb = norm_batch(img[None]).to(device)
        with torch.no_grad():
            pred = int(model(xb).argmax(1))
        cam = cam_for(model, xb, pred)

        # mask-based localisation (only rows with an official mask)
        mp = None
        if r["mask_available"] == "1":
            ocls, obase = r["orig"].split("/")
            mp = midx.get((ocls.lower(), obase.lower()))
        if mp:
            maskable += 1
            m = np.asarray(Image.open(mp).convert("L").resize((SIZE, SIZE), Image.BILINEAR)) > 127
            ring = np.ones((SIZE, SIZE), bool)
            ring[20:-20, 20:-20] = False
            tot = cam.sum() + 1e-9
            cam_energy_lung.append(float(cam[m].sum() / tot))
            cam_energy_border.append(float(cam[ring].sum() / tot))
            ok = bool(m[int(np.argmax(cam) // SIZE), int(np.argmax(cam) % SIZE)])
            hit.append(ok)
            per_class[y]["hit"] += int(ok); per_class[y]["energy"].append(cam_energy_lung[-1])

        pc, pr = deletion_curve(model, img, cam, pred)
        auc_c = float(np.mean(pc)); auc_r = float(np.mean(pr))
        del_cam_auc.append(auc_c); del_rand_auc.append(auc_r)
        del_cam_final.append(pc[-1]); del_rand_final.append(pr[-1])
        per_class[y]["n"] += 1
        per_class[y]["del_cam"].append(auc_c); per_class[y]["del_rand"].append(auc_r)
        if i % 200 == 0:
            print("processed", i, flush=True)

    def m(x):
        return float(np.mean(x)) if len(x) else float("nan")

    stats = {
        "n_dev": len(rows), "n_maskable": maskable,
        "cam_energy_inside_lung_mean": round(m(cam_energy_lung), 4),
        "cam_energy_border_mean": round(m(cam_energy_border), 4),
        "pointing_game_accuracy": round(m(hit), 4),
        "deletion_auc_cam_mean": round(m(del_cam_auc), 4),
        "deletion_auc_random_mean": round(m(del_rand_auc), 4),
        "deletion_final_prob_cam": round(m(del_cam_final), 4),
        "deletion_final_prob_random": round(m(del_rand_final), 4),
        "per_class": {
            CLS[c]: {"n": v["n"],
                     "deletion_auc_cam": round(m(v["del_cam"]), 4),
                     "deletion_auc_random": round(m(v["del_rand"]), 4),
                     "pointing_game": round(v["hit"] / max(1, int(sum(1 for rr in rows if int(rr["label"]) == c))), 4),
                     "cam_energy_inside_lung": round(m(v["energy"]), 4)}
            for c, v in per_class.items()
        },
        "note": "Grad-CAM of predicted class; deletion masks top-k CAM cells on an 8x8 grid vs random order; "
                "lower deletion AUC = more faithful to the model's decision. dev only.",
    }
    json.dump(stats, open(os.path.join(OUT, "summary.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    print("DONE")


if __name__ == "__main__":
    main()