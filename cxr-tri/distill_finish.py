"""从已训练的 student_f*.pt 计算 OOF 指标、导出 ONNX、测 CPU 延迟。"""
import csv
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import mobilenet_v3_small

from cxr_config import WS
FOLDS = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2", "dev_folds_v2.csv")
OUTD = os.path.join(WS, "cxr-tri", "experiments", "distill")
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class DS(Dataset):
    def __init__(self, paths, size=160):
        self.paths = paths
        self.tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                                      transforms.Normalize(MEAN, STD)])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return self.tf(Image.open(self.paths[i]).convert("RGB"))


def macro_auc(P, y):
    from itertools import combinations
    aucs = []
    for a, b in combinations(range(3), 2):
        m = np.isin(y, [a, b])
        s = P[m][:, a] - P[m][:, b]
        lab = (y[m] == a).astype(int)
        n1 = lab.sum(); n0 = len(lab) - n1
        if n1 == 0 or n0 == 0:
            continue
        order = np.argsort(s)
        ranks = np.empty(len(s)); ranks[order] = np.arange(1, len(s) + 1)
        aucs.append((ranks[lab == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    return float(np.mean(aucs))


def student():
    m = mobilenet_v3_small(weights=None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, 3)
    return m


def main():
    rows = [r for r in csv.DictReader(open(FOLDS, encoding="utf-8", newline="")) if r["split"] == "dev"]
    paths = [r["path"] for r in rows]
    y = np.array([int(r["label"]) for r in rows])
    fold = np.array([int(r["rep0"]) for r in rows])
    ds = DS(paths)
    P = np.zeros((len(y), 3))
    for k in range(5):
        s = student()
        s.load_state_dict(torch.load(os.path.join(OUTD, "student_f%d.pt" % k), map_location="cpu"))
        s.to(DEV).eval()
        idx = np.where(fold == k)[0]
        dl = DataLoader(torch.utils.data.Subset(ds, idx.tolist()), batch_size=128, num_workers=4)
        out = []
        with torch.no_grad():
            for x in dl:
                out.append(torch.softmax(s(x.to(DEV)), 1).cpu().numpy())
        P[idx] = np.concatenate(out)
        print("fold", k, "auc", macro_auc(P[idx], y[idx]), flush=True)

    pred = P.argmax(1)
    rec = [float((pred[y == c] == c).mean()) for c in range(3)]
    f1s = []
    for c in range(3):
        tp = ((pred == c) & (y == c)).sum(); fp = ((pred == c) & (y != c)).sum(); fn = ((pred != c) & (y == c)).sum()
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    T = np.load(os.path.join(OUTD, "teacher_probs.npy"))
    res = {"n": len(y), "macro_auc": macro_auc(P, y), "accuracy": float((pred == y).mean()),
           "macro_f1": float(np.mean(f1s)), "per_class_recall": rec, "teacher_macro_auc": macro_auc(T, y)}

    s = student()
    s.load_state_dict(torch.load(os.path.join(OUTD, "student_f0.pt"), map_location="cpu"))
    s.eval()
    onnx_path = os.path.join(OUTD, "student.onnx")
    torch.onnx.export(s, torch.randn(1, 3, 160, 160), onnx_path, opset_version=17,
                      input_names=["image"], output_names=["logits"], dynamic_axes={"image": {0: "batch"}})
    res["onnx_bytes"] = os.path.getsize(onnx_path)

    x = torch.randn(1, 3, 160, 160)
    with torch.no_grad():
        for _ in range(10):
            s(x)
        t0 = time.time()
        for _ in range(100):
            s(x)
    res["cpu_latency_ms_torch"] = round((time.time() - t0) * 1000 / 100, 2)

    try:
        import onnxruntime as ort
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0].name
        arr = x.numpy()
        for _ in range(10):
            sess.run(None, {inp: arr})
        t0 = time.time()
        for _ in range(100):
            sess.run(None, {inp: arr})
        res["cpu_latency_ms_ort"] = round((time.time() - t0) * 1000 / 100, 2)
    except Exception as e:
        res["ort_error"] = str(e)[:300]

    json.dump(res, open(os.path.join(OUTD, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()