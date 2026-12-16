# -*- coding: utf-8 -*-
"""Build deployable Student ONNX + calibration + fixed fixtures for the service.

Run:  python cxr-tri/export_service.py
Outputs (under cxr-tri/service/):
  student_service.onnx   logits + last feature map, for the FastAPI demo
  cam_weights.npy        linear class projection for gradient-free CAM
  model_manifest.json    q / tau / model hash / samples metadata
  fixtures/sample_*.jpg  three fixed samples used by the startup self-check
  expected.json          offline probabilities and decisions for those samples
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
WS = Path(os.environ.get("CXR_WS", HERE.parent))
EXP_DIR = Path(os.environ.get("CXR_EXPERIMENTS", HERE / "experiments"))
FOLD_CSV = HERE / "manifests" / "frozen_v2" / "calib_v2.csv"
SERVICE_DIR = Path(os.environ.get("CXR_SERVICE_DIR", HERE / "service"))

LABELS = ["Normal", "Lung_Opacity", "Viral_Pneumonia"]
ALPHA = 0.10
SEED = 2026


def _clean_old_fixtures(fixtures: Path) -> None:
    if fixtures.exists():
        for p in fixtures.glob("sample_*.jpg"):
            p.unlink()
    fixtures.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Export Student ONNX and service calibration assets")
    ap.add_argument("--service-dir", default=str(SERVICE_DIR))
    args = ap.parse_args()
    service_dir = Path(args.service_dir).resolve()
    service_dir.mkdir(parents=True, exist_ok=True)

    # Late imports so `--help` works without torch.
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    from torchvision.models import mobilenet_v3_small

    from service.engine import (
        DISCLAIMER, IMAGE_SIZE, CXRService, aps_class_scores, conformal_set,
        decode_image, mondrian_quantiles, preprocess,
    )

    student_pt = EXP_DIR / "distill" / "student_f0.pt"
    if not student_pt.exists():
        raise FileNotFoundError(f"缺少蒸馏学生权重 {student_pt}")
    if not FOLD_CSV.exists():
        raise FileNotFoundError(f"缺少校准集清单 {FOLD_CSV}")

    state = torch.load(student_pt, map_location="cpu", weights_only=True)
    net = mobilenet_v3_small(weights=None)
    net.classifier[3] = nn.Linear(net.classifier[3].in_features, 3)
    net.load_state_dict(state)
    net.eval()

    class ServiceWrap(nn.Module):
        def __init__(self, base: nn.Module):
            super().__init__()
            self.base = base

        def forward(self, x: torch.Tensor):
            feat = self.base.features(x)
            pooled = self.base.avgpool(feat)
            logits = self.base.classifier(torch.flatten(pooled, 1))
            return logits, feat

    wrap = ServiceWrap(net).eval()
    onnx_path = service_dir / "student_service.onnx"
    dummy = torch.randn(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    with torch.no_grad():
        torch.onnx.export(
            wrap, dummy, str(onnx_path), opset_version=17,
            input_names=["image"], output_names=["logits", "features"],
            dynamic_axes={"image": {0: "batch"}},
        )
    onnx_bytes = onnx_path.read_bytes()
    onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()

    w1 = state["classifier.0.weight"].detach().cpu().numpy().astype(np.float32)
    w2 = state["classifier.3.weight"].detach().cpu().numpy().astype(np.float32)
    cam_weights = (w2 @ w1).astype(np.float32)
    np.save(service_dir / "cam_weights.npy", cam_weights)

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inp_name = session.get_inputs()[0].name
    out_names = [o.name for o in session.get_outputs()]
    if "features" not in out_names:
        raise RuntimeError(f"ONNX 导出缺少 features 输出: {out_names}")

    rows = list(csv.DictReader(open(FOLD_CSV, encoding="utf-8", newline="")))
    rows = [r for r in rows if r.get("split", "calib") in ("calib", "")]
    paths = [r["path"] for r in rows]
    y = np.array([int(r["label"]) for r in rows], dtype=int)
    probs = np.zeros((len(rows), 3), dtype=np.float64)
    for i, path in enumerate(paths):
        im = decode_image(Path(path).read_bytes())
        arr = preprocess(im)
        outs = session.run(["logits", "features"], {inp_name: arr})
        z = np.asarray(outs[0], dtype=np.float64)[0]
        z = z - z.max()
        e = np.exp(z)
        probs[i] = e / e.sum()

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
    pred_all = probs.argmax(1)
    sample_names = [
        "sample_0_normal.jpg",
        "sample_1_lung_opacity.jpg",
        "sample_2_viral_pneumonia.jpg",
    ]
    # Fixtures should demonstrate the normal (negative / positive) paths rather
    # than accidentally hitting an empty conformal set after fallback.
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
        dst = fixtures / fname
        shutil.copyfile(paths[pick], dst)
        samples.append({
            "file": f"fixtures/{fname}",
            "name": f"calib 样本 · {LABELS[c]}",
            "label": c,
            "label_name": LABELS[c],
            "singleton_set": not fallback,
        })

    manifest = {
        "schema_version": "service-v1.0",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "model": "MobileNetV3-Small 学生模型（fold0，蒸馏自 DenseNet121 rep0 五折教师）",
        "onnx": "student_service.onnx",
        "onnx_sha256": onnx_sha,
        "onnx_bytes": len(onnx_bytes),
        "cam_weights": "cam_weights.npy",
        "labels": LABELS,
        "image_size": IMAGE_SIZE,
        "alpha": ALPHA,
        "q": [float(x) for x in q],
        "q_source": f"Mondrian APS，学生 fold0 在 calib_B（n={len(idx_b)}，seed=2026）上校准",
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
        "samples": samples,
        "expected": "expected.json",
        "ensemble_variance": "unavailable_single_student",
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
    expected = {"schema_version": "service-fixtures-v1.0", "tol": 0.0002, "items": items}
    (service_dir / "expected.json").write_text(
        json.dumps(expected, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    final = CXRService(service_dir=service_dir, strict_startup=True)
    print(json.dumps({
        "service_dir": str(service_dir),
        "onnx_bytes": len(onnx_bytes),
        "q": manifest["q"],
        "q_calibration": manifest["q_calibration"],
        "tau": manifest["tau"],
        "tau_metrics": manifest["tau_metrics"],
        "startup_selfcheck": final.startup_selfcheck,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
