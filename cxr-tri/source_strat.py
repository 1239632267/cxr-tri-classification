"""W5-6 ④ 来源分层复跑：在现有 dev OOF 上按来源分层计算 AUC/校准差。
来源与类别 1:1 绑定（Normal/Opacity→RSNA，Viral→Kaggle），kaggle 只有单类，
因此可算的只有 rsna / unknown 的 Normal-vs-Opacity 二分类 AUC；单类来源只报准确率与平均概率。
"""
import json
import os
from collections import Counter

import numpy as np

from cxr_config import WS
OOF = os.path.join(WS, "cxr-tri", "experiments", "p6_formal", "oof_formal.csv")
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2", "manifest_v2.csv")
OUT = os.path.join(WS, "cxr-tri", "experiments", "source_strat.json")
RNG = np.random.default_rng(2026)


def load_csv(p):
    import csv
    with open(p, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def auc(score, label):
    y = np.asarray(label)
    s = np.asarray(score)
    n1 = (y == 1).sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    order = np.argsort(s)
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def boot_auc(score, label, cluster, n=1000):
    y = np.asarray(label)
    s = np.asarray(score)
    cl = np.asarray(cluster)
    uc = np.unique(cl)
    vals = []
    for _ in range(n):
        pick = RNG.choice(uc, len(uc), replace=True)
        idx = np.concatenate([np.where(cl == c)[0] for c in pick])
        a = auc(s[idx], y[idx])
        if a is not None:
            vals.append(a)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None


def ece(prob, y, bins=10):
    conf = prob.max(axis=1)
    pred = prob.argmax(axis=1)
    acc = (pred == y).astype(float)
    e = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        m = (conf > lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def main():
    oof = [r for r in load_csv(OOF) if r["rep"] == "0"]
    man = {r["path"].replace("\\", "/"): r for r in load_csv(MAN)}
    rows = []
    for r in oof:
        m = man.get(r["path"].replace("\\", "/"))
        if not m:
            continue
        rows.append(dict(path=r["path"], cls=r["class"], cluster=int(r["cluster"]),
                         src=m["source"], y=int(r["y"]),
                         p=[float(r["p0"]), float(r["p1"]), float(r["p2"])]))
    res = {"n": len(rows), "by_source": {}}
    for src in ["rsna", "kaggle_cxr", "unknown"]:
        sub = [r for r in rows if r["src"] == src]
        if not sub:
            continue
        y = np.array([r["y"] for r in sub])
        P = np.array([r["p"] for r in sub])
        entry = {"n": len(sub), "class_counts": dict(Counter(r["cls"] for r in sub)),
                 "acc": float((P.argmax(1) == y).mean()), "ece": ece(P, y)}
        # Normal vs Opacity 二分类（仅当两类都有）
        mask = np.isin(y, [0, 1])
        if len(np.unique(y[mask])) == 2 and mask.sum() > 20:
            s = P[mask][:, 0]
            lab = (y[mask] == 0).astype(int)
            cl = [r["cluster"] for r, k in zip(sub, mask) if k]
            entry["normal_vs_opacity"] = {
                "n": int(mask.sum()),
                "auc_p_normal": auc(s, lab),
                "auc_ci": boot_auc(s, lab, cl, 500),
                "acc": float(((s > 0.5).astype(int) == lab).mean()),
            }
        res["by_source"][src] = entry
    # 3 类全量对照
    y = np.array([r["y"] for r in rows])
    P = np.array([r["p"] for r in rows])
    res["all"] = {"n": len(rows), "acc": float((P.argmax(1) == y).mean()), "ece": ece(P, y)}
    json.dump(res, open(OUT, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()