# -*- coding: utf-8 -*-
"""Dev-only robustness matrix: formal-baseline ensemble (15 fold models) on corrupted
dev images. No test data is touched. Produces per-corruption accuracy / macro-AUC and
the mean relative error rate (MRER) against the clean condition.

2026-12-15 修正：旧版用 rep0 的折号取用三套重复的 5 个模型，样本在 rep1/rep2 上
并非留出，结果虚高（旧产物 corruption.json 已标注作废，见 SUPERSEDED.md）。
现在按每个重复自己的折号取留出样本；输出写到 corruption_p6_3rep.json，不覆盖旧档。
"""
import csv
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torchvision.models import densenet121

from cxr_config import WS
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2", "dev_folds_v2.csv")
W = os.path.join(WS, "cxr-tri", "experiments", "p6_formal", "weights")
OUT = os.path.join(WS, "cxr-tri", "experiments", "robustness")
OUT_NAME = "corruption_p6_3rep.json"
os.makedirs(OUT, exist_ok=True)

SIZE = 160
BS = 128
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3)


def auc_bin(y, p):
    pos = y == 1; n1 = int(pos.sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    o = np.argsort(p); r = np.empty(len(p), dtype=np.float64)
    r[o] = np.arange(1, len(p) + 1); sp = p[o]; i = 0
    while i < len(p):
        j = i
        while j + 1 < len(p) and sp[j + 1] == sp[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((r[pos].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def macro_auc(y, P):
    return float(np.mean([auc_bin((y == c).astype(int), P[:, c]) for c in range(3)]))


def load_dev():
    rows = list(csv.DictReader(open(MAN, newline="", encoding="utf-8")))
    X = np.zeros((len(rows), SIZE, SIZE, 3), dtype=np.uint8)
    y = np.zeros(len(rows), dtype=np.int64)
    folds = {f"rep{r}": np.zeros(len(rows), dtype=np.int64) for r in range(3)}
    for i, r in enumerate(rows):
        X[i] = np.asarray(Image.open(r["path"]).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))
        y[i] = int(r["label"])
        for rep in range(3):
            folds[f"rep{rep}"][i] = int(r[f"rep{rep}"])
    return X, y, folds


def corrupt(X, name):
    out = X.copy()
    if name == "clean":
        return out
    if name.startswith("gauss"):
        s = float(name.split("_")[1]) * 255.0
        rng = np.random.RandomState(7)
        noise = rng.normal(0, s, size=X.shape).astype(np.float32)
        return np.clip(X.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if name.startswith("blur"):
        rad = float(name.split("_")[1])
        for i in range(len(X)):
            im = Image.fromarray(X[i]).filter(ImageFilter.GaussianBlur(rad))
            out[i] = np.asarray(im)
        return out
    if name.startswith("contrast"):
        c = float(name.split("_")[1])
        mid = 127.5
        return np.clip((X.astype(np.float32) - mid) * c + mid, 0, 255).astype(np.uint8)
    raise ValueError(name)


def apply_jpeg(X, q):
    out = np.zeros_like(X)
    for i in range(len(X)):
        import io
        buf = io.BytesIO()
        Image.fromarray(X[i]).save(buf, format="JPEG", quality=q)
        buf.seek(0)
        out[i] = np.asarray(Image.open(buf).convert("RGB"))
    return out


VARIANTS = ["clean", "gauss_0.02", "gauss_0.05", "gauss_0.10",
            "blur_1", "blur_2", "contrast_0.6", "contrast_1.5", "jpeg_30"]


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y, folds = load_dev()
    models = {}
    for r in range(3):
        for k in range(5):
            p = os.path.join(W, "formal_r%d_f%d.pt" % (r, k))
            m = densenet121(weights=None)
            m.classifier = torch.nn.Linear(m.classifier.in_features, 3)
            m.load_state_dict(torch.load(p, map_location=device, weights_only=True))
            m.to(device).eval()
            models[(r, k)] = m
    print("models:", len(models), flush=True)
    res = {}
    clean_err = None
    for v in VARIANTS:
        Xi = X if v == "clean" else (apply_jpeg(X, int(v.split("_")[1])) if v.startswith("jpeg")
                                     else corrupt(X, v))
        probs_sum = np.zeros((len(y), 3), dtype=np.float64)
        with torch.no_grad():
            for (r, k), m in models.items():
                idx = np.where(folds[f"rep{r}"] == k)[0]
                for s in range(0, len(idx), BS):
                    b = idx[s:s + BS]
                    xb = (Xi[b].astype(np.float32) / 255.0 - MEAN) / STD
                    xb = torch.from_numpy(np.ascontiguousarray(xb.transpose(0, 3, 1, 2))).float().to(device)
                    probs_sum[b] += F.softmax(m(xb), dim=1).double().cpu().numpy()
        P = probs_sum / 3.0
        acc = float((P.argmax(1) == y).mean())
        auc = macro_auc(y, P)
        if v == "clean":
            clean_err = 1 - acc
        res[v] = {"accuracy": round(acc, 4), "macro_auc": round(auc, 4),
                  "error_rate": round(1 - acc, 4)}
        print(v, res[v], flush=True)
    for v in res:
        if v != "clean":
            res[v]["mrer"] = round((res[v]["error_rate"] - clean_err) / clean_err, 4)
    res["summary"] = {"clean_accuracy": round(1 - clean_err, 4),
                      "mean_mrer": round(float(np.mean([res[v]["mrer"] for v in VARIANTS if v != "clean"])), 4),
                      "note": "MRER=(E_c-E_clean)/E_clean per corruption, averaged over corruptions; "
                              "Hendrycks mCE normalises by the reference model, not implemented here"}
    json.dump(res, open(os.path.join(OUT, OUT_NAME), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
