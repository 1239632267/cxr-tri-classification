# -*- coding: utf-8 -*-
"""Build deployable DenseNet121 teacher-ensemble ONNX + calibration assets.

Run:  python cxr-tri/export_service.py
      python cxr-tri/export_service.py --reps 0 --folds 0,1,2,3,4
      python cxr-tri/export_service.py --reps 0,1,2 --folds 0,1,2,3,4   # 15-model ensemble

Outputs (under cxr-tri/service/):
  models/teacher_r{rep}_f{fold}.onnx   logits + last feature map per member
  cam_weights.npy                      (n_models, 3, C) linear class projections
  model_manifest.json                  q / tau / model hashes / samples metadata
  fixtures/sample_*.jpg                three fixed samples used by startup self-check
  expected.json                        offline probabilities and decisions for those samples
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

WS = Path(os.environ.get("CXR_WS", HERE.parent))
EXP_DIR = Path(os.environ.get("CXR_EXPERIMENTS", HERE / "experiments"))
FOLD_CSV = HERE / "manifests" / "frozen_v2" / "calib_v2.csv"
SERVICE_DIR = Path(os.environ.get("CXR_SERVICE_DIR", HERE / "service"))

LABELS = ["Normal", "Lung_Opacity", "Viral_Pneumonia"]
ALPHA = 0.10
SEED = 2026
DEFAULT_REPS = "0"
DEFAULT_FOLDS = "0,1,2,3,4"


def _clean_old_fixtures(fixtures: Path) -> None:
    if fixtures.exists():
        for p in fixtures.glob("sample_*.jpg"):
            p.unlink()
    fixtures.mkdir(parents=True, exist_ok=True)


def _load_teacher(pt: Path, torch, nn, densenet121):
    state = torch.load(pt, map_location="cpu", weights_only=True)
    net = densenet121(weights=None)
    net.classifier = nn.Linear(net.classifier.in_features, 3)
    net.load_state_dict(state)
    net.eval()
    return net


def _export_teacher_onnx(net, out_path: Path, torch, nn, image_size: int) -> None:
    import torch.nn.functional as F

    class TeacherWrap(nn.Module):
        def __init__(self, base: nn.Module):
            super().__init__()
            self.base = base

        def forward(self, x):
            feat = F.relu(self.base.features(x), inplace=False)
            pooled = F.adaptive_avg_pool2d(feat, (1, 1))
            logits = self.base.classifier(torch.flatten(pooled, 1))
            return logits, feat

    wrap = TeacherWrap(net).eval()
    dummy = torch.randn(1, 3, image_size, image_size)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            wrap, dummy, str(out_path), opset_version=17,
            input_names=["image"], output_names=["logits", "features"],
            dynamic_axes={
                "image": {0: "batch"}, "logits": {0: "batch"}, "features": {0: "batch"},
            },
            export_params=True,
        )


def _batch_probs(sessions, rows, batch_size: int, probs_out: np.ndarray) -> None:
    from service.engine import decode_image, preprocess

    names = [s.get_inputs()[0].name for s in sessions]
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        arrays = [
            preprocess(decode_image(Path(r["path"]).read_bytes())) for r in batch
        ]
        arr = np.concatenate(arrays, axis=0).astype(np.float32)
        logits = []
        for session, input_name in zip(sessions, names):
            logits.append(np.asarray(
                session.run(["logits"], {input_name: arr})[0], dtype=np.float64
            ))
        logits = np.mean(logits, axis=0)
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs_out[start:start + len(batch)] = exp / exp.sum(axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export DenseNet121 teacher-ensemble ONNX and service calibration assets")
    ap.add_argument("--service-dir", default=str(SERVICE_DIR))
    ap.add_argument("--reps", default=DEFAULT_REPS, help="comma-separated P6 repeats, e.g. 0 or 0,1,2")
    ap.add_argument("--folds", default=DEFAULT_FOLDS, help="comma-separated fold indices")
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    reps = [int(x) for x in args.reps.split(",") if x.strip() != ""]
    folds = [int(x) for x in args.folds.split(",") if x.strip() != ""]
    if not reps or not folds:
        raise ValueError("--reps 和 --folds 不能为空")
    for rep in reps:
        for fold in folds:
            if not 0 <= fold <= 4:
                raise ValueError(f"fold 超出范围: {fold}")
    service_dir = Path(args.service_dir).resolve()
    service_dir.mkdir(parents=True, exist_ok=True)

    # Late imports so `--help` works without torch.
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    from torchvision.models import densenet121

    from service.engine import (
        DISCLAIMER, IMAGE_SIZE, CXRService, aps_class_scores, conformal_set,
        mondrian_quantiles,
    )

    if not FOLD_CSV.exists():
        raise FileNotFoundError(f"缺少校准集清单 {FOLD_CSV}")

    weight_dir = EXP_DIR / "p6_formal" / "weights"
    model_specs = []
    for rep in reps:
        for fold in folds:
            pt = weight_dir / f"formal_r{rep}_f{fold}.pt"
            if not pt.exists():
                raise FileNotFoundError(f"缺少教师权重 {pt}")
            model_specs.append((rep, fold, pt))

    # Export every member to its own ONNX file (each stays under GitHub's 100 MB per-file limit).
    entries = []
    cam_weights = []
    for rep, fold, pt in model_specs:
        net = _load_teacher(pt, torch, nn, densenet121)
        rel = f"models/teacher_r{rep}_f{fold}.onnx"
        out_path = service_dir / rel
        _export_teacher_onnx(net, out_path, torch, nn, IMAGE_SIZE)
        entry = {
            "onnx": rel,
            "sha256": hashlib.sha256(out_path.read_bytes()).hexdigest(),
            "bytes": out_path.stat().st_size,
            "rep": rep,
            "fold": fold,
        }
        entries.append(entry)
        cam_weights.append(
            net.classifier.weight.detach().cpu().numpy().astype(np.float32)
        )
        print(f"exported {rel}: {entry['bytes']} bytes", flush=True)
        del net

    np.save(service_dir / "cam_weights.npy", np.stack(cam_weights, axis=0).astype(np.float32))
    combined_sha = hashlib.sha256(
        "".join(e["sha256"] for e in entries).encode("ascii")
    ).hexdigest()
    total_bytes = sum(e["bytes"] for e in entries)

    sessions = [
        ort.InferenceSession(str(service_dir / e["onnx"]), providers=["CPUExecutionProvider"])
        for e in entries
    ]

    rows = list(csv.DictReader(open(FOLD_CSV, encoding="utf-8", newline="")))
    rows = [r for r in rows if r.get("split", "calib") in ("calib", "")]
    y = np.array([int(r["label"]) for r in rows], dtype=int)
    probs = np.zeros((len(rows), 3), dtype=np.float64)
    _batch_probs(sessions, rows, args.batch_size, probs)
    pred_all = probs.argmax(1)

    # Same stratified split as calib_conformal.py: first half of each class -> A,
    # second half -> B.  q is fitted on B; tau is fitted on A.
    rng = np.random.RandomState(SEED)
    idx_a, idx_b = [], []
    for c in range(3):
        cls = np.where(y == c)[0]
        perm = rng.permutation(len(cls))
        idx_a.extend(cls[perm[: len(cls) // 2]].tolist())
        idx_b.extend(cls[perm[len(cls) // 2:]].tolist())
    idx_a = np.sort(np.array(idx_a, dtype=int))
    idx_b = np.sort(np.array(idx_b, dtype=int))

    scores_b = np.array([aps_class_scores(probs[i])[y[i]] for i in idx_b])
    q = mondrian_quantiles(scores_b, y[idx_b], ALPHA)
    sets_a = [conformal_set(probs[i], q) for i in idx_a]
    coverage_a = float(np.mean([y[i] in s for i, s in zip(idx_a, sets_a)]))
    mean_size_a = float(np.mean([len(s) for s in sets_a]))
    empty_a = float(np.mean([len(s) == 0 for s in sets_a]))

    abnormal = 1.0 - probs[:, 0]

    def fit_tau(scores: np.ndarray, labels: np.ndarray, target_sens: float = 0.95):
        ab = labels != 0
        candidates = np.unique(scores[ab])[::-1]
        for t in candidates:
            pred = scores >= t
            sens = float(pred[ab].mean())
            if sens >= target_sens - 1e-12:
                spec = float((~pred[~ab]).mean()) if (~ab).any() else float("nan")
                return float(t), sens, spec
        return float(scores.min()), 1.0, 0.0

    tau, tau_sens_a, tau_spec_a = fit_tau(abnormal[idx_a], y[idx_a])
    pred_b = abnormal[idx_b] >= tau
    tau_sens_b = float(pred_b[y[idx_b] != 0].mean())
    tau_spec_b = float((~pred_b[y[idx_b] == 0]).mean())

    fixtures = service_dir / "fixtures"
    _clean_old_fixtures(fixtures)
    sample_names = [
        "sample_0_normal.jpg",
        "sample_1_lung_opacity.jpg",
        "sample_2_viral_pneumonia.jpg",
    ]
    # Select singleton conformal-set examples for normal/positive paths.
    all_sets = [conformal_set(probs[i], q) for i in range(len(rows))]
    samples = []
    for c, fname in enumerate(sample_names):
        singleton = np.array([len(s) == 1 and s[0] == c for s in all_sets], dtype=bool)
        mask = (y == c) & (pred_all == c) & singleton
        fallback = False
        if not mask.any():
            mask = (y == c) & (pred_all == c)
            fallback = True
        if not mask.any():
            raise RuntimeError(f"calib 中没有预测正确的 class {c} 样例")
        cand = np.where(mask)[0]
        pick = int(cand[np.argmax(probs[cand, c])])
        shutil.copyfile(rows[pick]["path"], fixtures / fname)
        samples.append({
            "file": f"fixtures/{fname}",
            "name": f"calib 样本 · {LABELS[c]}",
            "label": c,
            "label_name": LABELS[c],
            "singleton_set": not fallback,
        })

    ensemble_desc = "rep" + "/".join(str(r) for r in reps) + f" · {len(folds)} 折"
    model_desc = f"DenseNet121 教师集成（{ensemble_desc}，共 {len(entries)} 个成员）"
    manifest = {
        "schema_version": "service-v1.1",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": model_desc,
        "model_type": "densenet121_teacher_ensemble",
        "ensemble_size": len(entries),
        "models": entries,
        "onnx_sha256": combined_sha,
        "onnx_bytes": total_bytes,
        "cam_weights": "cam_weights.npy",
        "cam_weights_shape": [len(entries), 3, 1024],
        "labels": LABELS,
        "image_size": IMAGE_SIZE,
        "alpha": ALPHA,
        "q": [float(x) for x in q],
        "q_source": f"Mondrian APS，{model_desc}在 calib_B（n={len(idx_b)}，seed=2026）上校准",
        "q_calibration": {
            "split": "calib_A",
            "n": int(len(idx_a)),
            "coverage": round(coverage_a, 4),
            "mean_set_size": round(mean_size_a, 4),
            "frac_empty": round(empty_a, 4),
        },
        "tau": float(tau),
        "tau_source": "abnormal mass = 1 - P(Normal)，在 calib_A 上取 sensitivity>=0.95 时 specificity 最大的阈值",
        "tau_metrics": {
            "fit_split": "calib_A",
            "fit_sensitivity": round(tau_sens_a, 4),
            "fit_specificity": round(tau_spec_a, 4),
            "holdout_split": "calib_B",
            "holdout_sensitivity": round(tau_sens_b, 4),
            "holdout_specificity": round(tau_spec_b, 4),
        },
        "calib_metrics": {
            "split": "calib_v2",
            "n": len(rows),
            "accuracy": round(float((pred_all == y).mean()), 4),
            "mean_top_probability": round(float(probs.max(1).mean()), 4),
        },
        "samples": samples,
        "expected": "expected.json",
        "ensemble_variance": "per-class probability variance across ensemble members",
        "disclaimer": DISCLAIMER,
    }
    (service_dir / "model_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    probe = CXRService(service_dir=service_dir, strict_startup=False)
    items = []
    for s in samples:
        res = probe.predict_bytes((service_dir / s["file"]).read_bytes(), include_cam=False)
        items.append({
            "file": s["file"],
            "label": s["label"],
            "probabilities": [res["probabilities"][lbl] for lbl in LABELS],
            "prediction": res["prediction"],
            "prediction_set": res["prediction_set"],
            "empty_set_fallback": res["empty_set_fallback"],
            "decision": res["decision"],
            "tau_decision": res["tau_decision"],
        })
    expected = {"schema_version": "service-fixtures-v1.1", "tol": 0.0002, "items": items}
    (service_dir / "expected.json").write_text(
        json.dumps(expected, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    final = CXRService(service_dir=service_dir, strict_startup=True)
    print(json.dumps({
        "service_dir": str(service_dir),
        "ensemble_size": len(entries),
        "onnx_bytes": total_bytes,
        "q": manifest["q"],
        "q_calibration": manifest["q_calibration"],
        "tau": manifest["tau"],
        "tau_metrics": manifest["tau_metrics"],
        "calib_metrics": manifest["calib_metrics"],
        "startup_selfcheck": final.startup_selfcheck,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
