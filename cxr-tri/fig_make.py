"""Render classification figures with PIL only (no matplotlib):
  fig_roc.png           per-class + macro one-vs-rest ROC on the sealed test set
  fig_confusion.png     3x3 confusion matrix (counts, test set)
  fig_cam.png           Grad-CAM attention gallery (dev, held-out fold model)

Numbers come from cxr-tri/experiments/calib_conformal/predictions_test.csv and
the official frozen folds; CAM uses the same cam_for as mechanism_probe.py.
"""
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from cxr_config import WS
EXP = os.path.join(WS, "cxr-tri", "experiments")
PRED = os.path.join(EXP, "calib_conformal", "predictions_test.csv")
FOLDS = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2", "dev_folds_v2.csv")
W = os.path.join(EXP, "p6_formal", "weights")
OUT = EXP
SIZE = 160
CLS = ["Normal", "Lung_Opacity", "Viral"]
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
CURVES = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (120, 120, 120)]
FONT = "C:/Windows/Fonts/msyh.ttc"


def font(sz, bold=False):
    try:
        return ImageFont.truetype(FONT, sz)
    except Exception:
        return ImageFont.load_default()


def load_preds():
    ys, ps = [], []
    with open(PRED, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            ys.append(int(r["y"]))
            ps.append([float(r["p0"]), float(r["p1"]), float(r["p2"])])
    return np.array(ys), np.array(ps)


def roc_curve(labels, score):
    order = np.argsort(-score)
    ys = labels[order]
    tp = np.cumsum(ys == 1)
    fp = np.cumsum(ys == 0)
    P, N = max(1, int((ys == 1).sum())), max(1, int((ys == 0).sum()))
    tpr = np.concatenate([[0.0], tp / P])
    fpr = np.concatenate([[0.0], fp / N])
    return fpr, tpr


def auc_of(fpr, tpr):
    return float(np.trapezoid(tpr, fpr)) if hasattr(np, "trapezoid") else float(np.trapz(tpr, fpr))


def draw_roc(y, p):
    S = 2
    Wd, H = 1100, 980
    img = Image.new("RGB", (Wd, H), "white")
    d = ImageDraw.Draw(img)
    left, top, right, bottom = 110, 110, 1030, 900
    d.rectangle([left, top, right, bottom], outline=(60, 60, 60), width=2)
    for i in range(1, 10):
        gx = left + (right - left) * i / 10
        gy = bottom - (bottom - top) * i / 10
        d.line([gx, top, gx, bottom], fill=(228, 228, 228), width=1)
        d.line([left, gy, right, gy], fill=(228, 228, 228), width=1)
    d.line([left, bottom, right, top], fill=(150, 150, 150), width=2)
    f2 = font(22)
    f3 = font(26)
    f4 = font(30, True)
    d.text((right - 250, bottom - 40), "random (AUC 0.500)", font=f2, fill=(120, 120, 120))

    tprs = []
    class_aucs = []
    for k in range(3):
        fpr, tpr = roc_curve((y == k).astype(int), p[:, k])
        a = auc_of(fpr, tpr)
        class_aucs.append(a)
        pts = [(left + x * (right - left), bottom - yy * (bottom - top)) for x, yy in zip(fpr, tpr)]
        d.line(pts, fill=CURVES[k], width=4)
        tprs.append((fpr, tpr))
        lab = "%s  AUC %.4f" % (CLS[k], a)
        d.text((right - 470, top + 20 + k * 34), lab, font=f3, fill=CURVES[k])
    # macro: average of the three curves on a common grid
    grid = np.linspace(0, 1, 201)
    macro = np.mean([np.interp(grid, fpr, tpr) for fpr, tpr in tprs], axis=0)
    a_macro = float(np.mean(class_aucs))
    pts = [(left + x * (right - left), bottom - yy * (bottom - top)) for x, yy in zip(grid, macro)]
    d.line(pts, fill=CURVES[3], width=5)
    d.text((right - 470, top + 20 + 3 * 34), "macro (mean of class AUCs)  AUC %.4f" % a_macro, font=f3, fill=CURVES[3])
    d.text((left, 30), "ROC curves on the sealed test set (n=%d)" % len(y), font=f4, fill=(20, 20, 20))
    d.text(((left + right) / 2 - 90, bottom + 22), "False Positive Rate", font=f2, fill=(40, 40, 40))
    d.text((left - 70, bottom - 120), "True Positive", font=f2, fill=(40, 40, 40))
    d.text((left - 70, bottom - 92), "Rate", font=f2, fill=(40, 40, 40))
    pth = os.path.join(OUT, "fig_roc.png")
    img.save(pth)
    return {"macro_auc": a_macro, "path": pth}


def draw_confusion(y, p):
    pred = p.argmax(1)
    cm = np.zeros((3, 3), dtype=int)
    for t, q in zip(y, pred):
        cm[t, q] += 1
    vmax = int(cm.max())
    cw, ch = 190, 130
    left, top = 190, 150
    Wd, H = left + cw * 3 + 250, top + ch * 3 + 160
    img = Image.new("RGB", (Wd, H), "white")
    d = ImageDraw.Draw(img)
    f3, f2, f4 = font(24, True), font(22), font(30, True)
    for r in range(3):
        for c in range(3):
            x0, y0 = left + c * cw, top + r * ch
            v = cm[r, c] / max(1, vmax)
            base = np.array([247, 251, 255], float)
            blue = np.array([31, 56, 100], float)
            col = tuple(int(vv) for vv in (base * (1 - v ** 0.6) + blue * (v ** 0.6)))
            d.rectangle([x0, y0, x0 + cw, y0 + ch], fill=col, outline="white", width=3)
            txt = str(int(cm[r, c]))
            bb = d.textbbox((0, 0), txt, font=f3)
            d.text((x0 + (cw - (bb[2] - bb[0])) / 2, y0 + (ch - (bb[3] - bb[1])) / 2 - 4),
                   txt, font=f3, fill="white" if v > 0.45 else (20, 20, 20))
    for c in range(3):
        bb = d.textbbox((0, 0), CLS[c], font=f3)
        d.text((left + c * cw + (cw - (bb[2] - bb[0])) / 2, top - 46), CLS[c], font=f3, fill=(30, 30, 30))
    for r in range(3):
        bb = d.textbbox((0, 0), CLS[r], font=f2)
        d.text((left - (bb[2] - bb[0]) - 28, top + r * ch + ch / 2 - 14), CLS[r], font=f2, fill=(30, 30, 30))
    d.text((left - 120, top - 46), "Predicted", font=f3, fill=(30, 30, 30))
    d.text((left - 120, top + 3 * ch + 26), "True", font=f3, fill=(30, 30, 30))
    acc = (pred == y).mean()
    d.text((40, 30), "Confusion matrix, sealed test set (n=%d, accuracy %.4f)" % (len(y), acc),
           font=f4, fill=(20, 20, 20))
    pth = os.path.join(OUT, "fig_confusion.png")
    img.save(pth)
    return {"acc": float(acc), "cm": cm.tolist(), "path": pth}


def jet(v):
    v = np.clip(v, 0, 1)
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return np.stack([r, g, b], -1)


def cam_for(model, xb, target):
    acts = []

    def fh(m, i, o):
        c = o.clone()
        acts.append(c)
        return c

    h = model.features.register_forward_hook(fh)
    out = model(xb)
    h.remove()
    grads = torch.autograd.grad(out[0, target], acts[0])[0]
    a = acts[0]
    w = grads.mean(dim=(2, 3), keepdim=True)
    cam = F.relu((w * a).sum(dim=1))[0]
    cam = F.interpolate(cam[None, None], size=(SIZE, SIZE), mode="bilinear", align_corners=False)[0, 0]
    if cam.max() > 0:
        cam = cam / cam.max()
    return cam.detach().cpu().numpy()


def norm_batch(imgs):
    x = np.stack([np.asarray(im.resize((SIZE, SIZE), Image.BILINEAR), dtype=np.float32) / 255.0 for im in imgs])
    x = (x - MEAN) / STD
    return torch.from_numpy(x.transpose(0, 3, 1, 2)).float()


def pick_rows(n_per=2):
    rows = []
    with open(FOLDS, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    picks = []
    for c in range(3):
        sub = [r for r in rows if r["mask_available"] == "1" and int(r["label"]) == c]
        sub.sort(key=lambda r: r["path"])
        picks.extend(sub[:n_per])
    return picks


def main():
    y, p = load_preds()
    res = {}
    res["roc"] = draw_roc(y, p)
    res["confusion"] = draw_confusion(y, p)

    torch.set_grad_enabled(True)
    picks = pick_rows(2)
    models = {}
    cell = 160
    gap = 6
    cols = 2
    Wd = 40 + cols * (cell * 3 + 2 * gap + 22)
    H = 110 + 3 * (cell + 64)
    canvas = Image.new("RGB", (Wd, H), "white")
    d = ImageDraw.Draw(canvas)
    f2, f3 = font(20, True), font(16)
    d.text((40, 26), "Grad-CAM examples (dev, model not trained on the sample)", font=font(28, True), fill=(20, 20, 20))
    y0 = 100
    for idx, r in enumerate(picks):
        cls = int(r["label"])
        fold = int(r["rep0"])
        if fold not in models:
            from torchvision.models import densenet121 as _dn
            m = _dn(weights=None)
            m.classifier = torch.nn.Linear(m.classifier.in_features, 3)
            m.load_state_dict(torch.load(os.path.join(W, "formal_r0_f%d.pt" % fold), map_location="cpu", weights_only=True))
            m.eval()
            models[fold] = m
        m = models[fold]
        im = Image.open(r["path"]).convert("RGB")
        xb = norm_batch([im])
        with torch.no_grad():
            pr = F.softmax(m(xb), dim=1)[0]
        tgt = int(pr.argmax())
        cam = cam_for(m, xb, tgt)
        rgb = np.asarray(im.resize((cell, cell), Image.BILINEAR), dtype=np.float32) / 255.0
        hot = jet(cam)
        over = (rgb * 0.55 + hot * 0.45)
        base = y0 + (idx // cols) * (cell + 64)
        ax = 40
        for j, arr in enumerate([rgb, hot, over]):
            xi = ax + j * (cell + gap) + (idx % cols) * (cell * 3 + 2 * gap + 22)
            canvas.paste(Image.fromarray(np.uint8(np.clip(arr, 0, 1) * 255)), (xi, base))
            d.rectangle([xi, base, xi + cell, base + cell], outline=(180, 180, 180), width=1)
        ax = 40 + (idx % cols) * (cell * 3 + 2 * gap + 22)
        d.text((ax, base + cell + 8), "%s  pred=%s (p=%.2f)" % (CLS[cls], CLS[tgt], float(pr[tgt])), font=f2, fill=(30, 30, 30))
        d.text((ax, base + cell + 32), "orig / CAM / overlay", font=f3, fill=(110, 110, 110))
    pth = os.path.join(OUT, "fig_cam.png")
    canvas.save(pth)
    res["cam"] = {"path": pth, "n": len(picks), "per_class": 2}
    with open(os.path.join(OUT, "figures.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
