"""W5-6 ③ 蒸馏 + ONNX 服务：MobileNetV3-Small 学生，5 折蒸馏自 DenseNet121 教师（rep0 折模型）。
产物 cxr-tri/experiments/distill/{student_f*.pt, student.onnx, report.json}
"""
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
TEACH_W = os.path.join(WS, "cxr-tri", "experiments", "p6_formal", "weights")
OUTD = os.path.join(WS, "cxr-tri", "experiments", "distill")
os.makedirs(OUTD, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]


class DS(Dataset):
    def __init__(self, paths, ys, train, size=160):
        self.paths, self.ys, self.train = paths, ys, train
        self.tf = transforms.Compose([
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.train and np.random.rand() < 0.5:
            from PIL import ImageOps
            img = ImageOps.mirror(img)
        return self.tf(img), self.ys[i]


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


def teacher_probs(paths, fold, bs=128):
    """每个样本用它所在折的 held-out 教师模型出概率。"""
    from torchvision.models import densenet121
    probs = np.zeros((len(paths), 3))
    ds = DS(np.array(paths), [0] * len(paths), False)
    dl = DataLoader(ds, batch_size=bs, shuffle=False, num_workers=4)
    for k in range(5):
        idx = np.where(fold == k)[0]
        m = densenet121(weights=None)
        m.classifier = nn.Linear(m.classifier.in_features, 3)
        m.load_state_dict(torch.load(os.path.join(TEACH_W, "formal_r0_f%d.pt" % k), map_location="cpu"))
        m.to(DEV).eval()
        sub = torch.utils.data.Subset(ds, idx.tolist())
        dsub = DataLoader(sub, batch_size=bs, shuffle=False, num_workers=4)
        out = []
        with torch.no_grad():
            for x, _ in dsub:
                out.append(torch.softmax(m(x.to(DEV)), 1).cpu().numpy())
        probs[idx] = np.concatenate(out)
    return probs


def main():
    rows = list(csv.DictReader(open(FOLDS, encoding="utf-8", newline="")))
    rows = [r for r in rows if r["split"] == "dev"]
    paths = [r["path"] for r in rows]
    ys = np.array([int(r["label"]) for r in rows])
    fold = np.array([int(r["rep0"]) for r in rows])

    tpath = os.path.join(OUTD, "teacher_probs.npy")
    if os.path.exists(tpath):
        T = np.load(tpath)
    else:
        T = teacher_probs(paths, fold)
        np.save(tpath, T)
    print("teacher auc", macro_auc(T, ys), flush=True)

    P = np.zeros((len(ys), 3))
    for k in range(5):
        torch.manual_seed(0)
        stu = mobilenet_v3_small(weights=None)
        stu.classifier[3] = nn.Linear(stu.classifier[3].in_features, 3)
        stu.to(DEV)
        tr = fold != k
        va = ~tr
        dtr = DS([p for p, t in zip(paths, tr) if t], ys[tr].tolist(), True)
        dl = DataLoader(dtr, batch_size=64, shuffle=True, num_workers=4, drop_last=True)
        opt = torch.optim.AdamW(stu.parameters(), lr=3e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 30)
        tl = torch.from_numpy(T[tr]).float()
        for ep in range(30):
            stu.train()
            i = 0
            for x, y in dl:
                n = x.size(0)
                x = x.to(DEV)
                logit = stu(x)
                soft = torch.log_softmax(logit, 1)
                loss = 0.5 * nn.functional.kl_div(soft, tl[i:i + n].to(DEV), reduction="batchmean") \
                    + 0.5 * nn.functional.cross_entropy(logit, y.to(DEV), label_smoothing=0.05)
                opt.zero_grad(); loss.backward(); opt.step()
                i += n
            sch.step()
        torch.save(stu.state_dict(), os.path.join(OUTD, "student_f%d.pt" % k))
        stu.eval()
        dva = DS([p for p, t in zip(paths, va) if t], ys[va].tolist(), False)
        dlv = DataLoader(dva, batch_size=128, shuffle=False)
        out = []
        with torch.no_grad():
            for x, _ in dlv:
                out.append(torch.softmax(stu(x.to(DEV)), 1).cpu().numpy())
        P[va] = np.concatenate(out)
        print("fold", k, "auc", macro_auc(P[va], ys[va]), flush=True)

    pred = P.argmax(1)
    rec = [float((pred[ys == c] == c).mean()) for c in range(3)]
    f1s = []
    for c in range(3):
        tp = ((pred == c) & (ys == c)).sum(); fp = ((pred == c) & (ys != c)).sum(); fn = ((pred != c) & (ys == c)).sum()
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
    res = {"n": len(ys), "macro_auc": macro_auc(P, ys), "accuracy": float((pred == ys).mean()),
           "macro_f1": float(np.mean(f1s)), "per_class_recall": rec, "teacher_macro_auc": macro_auc(T, ys)}

    # ONNX 导出（用 fold0 学生）
    from torchvision.models import mobilenet_v3_small as m3
    stu = m3(weights=None); stu.classifier[3] = nn.Linear(stu.classifier[3].in_features, 3)
    stu.load_state_dict(torch.load(os.path.join(OUTD, "student_f0.pt"), map_location="cpu")); stu.eval()
    onnx_path = os.path.join(OUTD, "student.onnx")
    torch.onnx.export(stu, torch.randn(1, 3, 160, 160), onnx_path, opset_version=17,
                      input_names=["image"], output_names=["logits"], dynamic_axes={"image": {0: "batch"}})
    res["onnx_bytes"] = os.path.getsize(onnx_path)

    # CPU 延迟（torch，batch=1）
    stu_cpu = stu.cpu().eval()
    x = torch.randn(1, 3, 160, 160)
    with torch.no_grad():
        for _ in range(10):
            stu_cpu(x)
        t0 = time.time()
        for _ in range(100):
            stu_cpu(x)
    res["cpu_latency_ms_torch"] = round((time.time() - t0) * 1000 / 100, 2)

    # onnxruntime 延迟（若可用）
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
        res["ort_error"] = str(e)[:200]

    json.dump(res, open(os.path.join(OUTD, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()