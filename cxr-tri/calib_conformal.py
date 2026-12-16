# -*- coding: utf-8 -*-
"""S1 + S2: temperature scaling on calib_A, Mondrian split-conformal on calib_B.

Fixed artifacts (written once, hashed):
  S1: temperature T fitted on calib_A (n=261) ONLY
  S2: per-class APS quantiles q_c from calib_B (n=261) ONLY, same-label split disjoint
Then evaluate coverage / set size on calib_A (held out from the conformal fit) as an
interim check before the test set is touched.

Model = ensemble of the 15 formal-baseline fold models (mean logit across models).
Split of calib: stratified by class, seed 2026, fixed BEFORE fitting.

Outputs -> cxr-tri/experiments/calib_conformal/
  calib_split.csv, logits_calib.npy, logits_test.npy, artifacts.json, report_S1S2.json
"""
import csv
import hashlib
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision.models import densenet121

from cxr_config import WS
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2")
W = os.path.join(WS, "cxr-tri", "experiments", "p6_formal", "weights")
OUT = os.path.join(WS, "cxr-tri", "experiments", "calib_conformal")
os.makedirs(OUT, exist_ok=True)

SIZE = 160
BS = 64
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
SEED = 2026
ALPHA = 0.10


def load_split(name):
    rows = list(csv.DictReader(open(os.path.join(MAN, name), newline="", encoding="utf-8")))
    return rows


def to_tensor(imgs_u8):
    x = imgs_u8.astype(np.float32) / 255.0
    x = (x - MEAN.reshape(1, 1, 1, 3)) / STD.reshape(1, 1, 1, 3)
    return torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))


def ensemble_logits(rows, device, tag):
    n = len(rows)
    acc = np.zeros((n, 3), dtype=np.float64)
    X = np.zeros((n, SIZE, SIZE, 3), dtype=np.uint8)
    for i, r in enumerate(rows):
        X[i] = np.asarray(Image.open(r["path"]).convert("RGB").resize((SIZE, SIZE), Image.BILINEAR))
    for rep in range(3):
        for k in range(5):
            model = densenet121(weights=None)
            model.classifier = torch.nn.Linear(model.classifier.in_features, 3)
            sd = torch.load(os.path.join(W, "formal_r%d_f%d.pt" % (rep, k)), map_location=device,
                            weights_only=True)
            model.load_state_dict(sd)
            model.to(device).eval()
            outs = []
            with torch.no_grad():
                for s in range(0, n, BS):
                    xb = to_tensor(X[s:s + BS]).to(device)
                    outs.append(model(xb).cpu().numpy())
            acc += np.concatenate(outs)
            del model
            torch.cuda.empty_cache()
    acc /= 15.0
    np.save(os.path.join(OUT, "logits_%s.npy" % tag), acc.astype(np.float32))
    return acc.astype(np.float32)


def ece(probs, y, bins=15):
    conf = probs.max(1)
    pred = probs.argmax(1)
    acc = (pred == y).astype(np.float64)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.sum() == 0:
            continue
        e += (m.sum() / len(y)) * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def fit_temperature(logits, y):
    z = torch.from_numpy(logits.astype(np.float64))
    yy = torch.from_numpy(y.astype(np.int64))
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.2, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z / torch.exp(log_t), yy)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).item())


def aps_scores(probs, y):
    """Adaptive prediction set score: cumulative prob mass up to and including true class."""
    order = np.argsort(-probs, axis=1)
    sorted_p = np.take_along_axis(probs, order, axis=1)
    cum = np.cumsum(sorted_p, axis=1)
    rank = np.array([int(np.where(order[i] == y[i])[0][0]) for i in range(len(y))])
    return cum[np.arange(len(y)), rank]


def mondrian_quantiles(scores, y, alpha):
    q = {}
    for c in range(3):
        s = np.sort(scores[y == c])
        n = len(s)
        k = int(np.ceil((n + 1) * (1 - alpha)))
        q[c] = float(s[min(k, n) - 1]) if k <= n else 1.0
        q[str(c) + "_n"] = n
    return q


def set_metrics(probs, y, q, alpha):
    scores_all = np.zeros((len(y), 3))
    sets = []
    for i in range(len(y)):
        order = np.argsort(-probs[i])
        sorted_p = probs[i][order]
        cum = np.cumsum(sorted_p)
        sc = np.empty(3)
        for c in range(3):
            r = int(np.where(order == c)[0][0])
            sc[c] = cum[r]
        sets.append([c for c in range(3) if sc[c] <= q[c] + 1e-9])
    cov = np.array([y[i] in sets[i] for i in range(len(y))])
    sizes = np.array([len(s) for s in sets])
    per_class = {}
    for c in range(3):
        m = y == c
        per_class[str(c)] = {"n": int(m.sum()),
                             "coverage": round(float(cov[m].mean()), 4) if m.sum() else None,
                             "mean_size": round(float(sizes[m].mean()), 4) if m.sum() else None}
    return {
        "coverage": round(float(cov.mean()), 4),
        "mean_set_size": round(float(sizes.mean()), 4),
        "frac_singleton": round(float((sizes == 1).mean()), 4),
        "frac_empty": round(float((sizes == 0).mean()), 4),
        "per_class": per_class,
    }, cov, sizes


def main():
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    calib = load_split("calib_v2.csv")
    test = load_split("test_v2.csv")
    print("calib", len(calib), "test", len(test), flush=True)

    logits_c = ensemble_logits(calib, dev, "calib")
    logits_t = ensemble_logits(test, dev, "test")
    y = np.array([int(r["label"]) for r in calib])

    # fixed stratified split 261/261
    rng = np.random.RandomState(SEED)
    idx_a, idx_b = [], []
    for c in range(3):
        cls = np.where(y == c)[0]
        perm = rng.permutation(len(cls))
        idx_a.extend(cls[perm[: len(cls) // 2]])
        idx_b.extend(cls[perm[len(cls) // 2:]])
    idx_a = np.sort(np.array(idx_a))
    idx_b = np.sort(np.array(idx_b))
    print("calib_A", len(idx_a), "calib_B", len(idx_b), flush=True)

    # --- S1: temperature on A only
    T = fit_temperature(logits_c[idx_a], y[idx_a])
    pA = F.softmax(torch.from_numpy(logits_c[idx_a]) / T, dim=1).numpy()
    pA_raw = F.softmax(torch.from_numpy(logits_c[idx_a]), dim=1).numpy()
    pB_raw = F.softmax(torch.from_numpy(logits_c[idx_b]), dim=1).numpy()
    pB = F.softmax(torch.from_numpy(logits_c[idx_b]) / T, dim=1).numpy()

    # --- S2: Mondrian APS on B, evaluated on A (disjoint from the fit)
    scoresB = aps_scores(pB, y[idx_b])
    q = mondrian_quantiles(scoresB, y[idx_b], ALPHA)
    metA, covA, sizeA = set_metrics(pA, y[idx_a], q, ALPHA)

    artifacts = {
        "version": "s1s2-v1.0",
        "alpha": ALPHA,
        "temperature": round(T, 6),
        "q": {str(c): q[c] for c in range(3)},
        "n_calib_B_per_class": {str(c): q[str(c) + "_n"] for c in range(3)},
        "split_seed": SEED,
        "calib_split": {"A": idx_a.tolist(), "B": idx_b.tolist()},
        "model": "ensemble of 15 formal_baseline fold models, mean logit",
        "aps": "cumulative prob mass up to and including true class",
        "fit_disjoint": True,
        "logits_calib_sha": hashlib.sha256(open(os.path.join(OUT, "logits_calib.npy"), "rb").read()).hexdigest(),
    }
    json.dump(artifacts, open(os.path.join(OUT, "artifacts.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    with open(os.path.join(OUT, "calib_split.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path", "class", "pool"])
        for i in idx_a:
            w.writerow([calib[i]["path"], calib[i]["class"], "A_temperature"])
        for i in idx_b:
            w.writerow([calib[i]["path"], calib[i]["class"], "B_conformal"])

    report = {
        "n_calib": len(calib), "n_A": len(idx_a), "n_B": len(idx_b),
        "S1_temperature": round(T, 6),
        "S1_ece": {
            "A_in_sample_before": round(ece(pA_raw, y[idx_a]), 4),
            "A_in_sample_after": round(ece(pA, y[idx_a]), 4),
            "B_out_of_sample_before": round(ece(pB_raw, y[idx_b]), 4),
            "B_out_of_sample_after": round(ece(pB, y[idx_b]), 4),
        },
        "S2_q": {str(c): round(q[c], 6) for c in range(3)},
        "S2_coverage_on_A_heldout": metA,
        "note": "A is disjoint from the conformal fit; coverage on A is the interim check. "
                "Test is evaluated only in S3 with T and q frozen here.",
    }
    json.dump(report, open(os.path.join(OUT, "report_S1S2.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("DONE")


if __name__ == "__main__":
    main()