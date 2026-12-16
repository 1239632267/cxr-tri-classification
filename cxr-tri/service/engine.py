# -*- coding: utf-8 -*-
"""Pure inference engine for the CXR demo service.

The engine has no FastAPI dependency, so the startup self-check, batch script
and tests can reuse exactly the same preprocessing, conformal prediction and
CAM code as the HTTP service.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError

LABELS = ["Normal", "Lung_Opacity", "Viral_Pneumonia"]
IMAGE_SIZE = 160
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
MAX_IMAGE_BYTES = 10 * 1024 * 1024
DISCLAIMER = (
    "仅用于科研与教学演示，不构成医学诊断；输出需由有资质的医生复核。"
)


def softmax(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    logits = logits - logits.max()
    e = np.exp(logits)
    return e / e.sum()


def decode_image(data: bytes) -> Image.Image:
    if not data:
        raise ValueError("图像内容为空")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            return im.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("无法解析图像文件，请上传 JPEG/PNG 胸片") from exc


def preprocess(im: Image.Image) -> np.ndarray:
    """Same eval transform as training: 160x160 RGB + ImageNet norm."""
    im = im.resize((IMAGE_SIZE, IMAGE_SIZE), Image.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return arr.transpose(2, 0, 1)[None, ...].astype(np.float32)


def aps_class_scores(probs: np.ndarray) -> np.ndarray:
    """APS score for every class: cumulative mass up to and including it."""
    probs = np.asarray(probs, dtype=np.float64)
    order = np.argsort(-probs)
    cum = np.cumsum(probs[order])
    scores = np.empty(len(probs), dtype=np.float64)
    for rank, cls in enumerate(order):
        scores[int(cls)] = cum[rank]
    return scores


def conformal_set(probs: np.ndarray, q: np.ndarray) -> list[int]:
    scores = aps_class_scores(probs)
    return [c for c in range(len(probs)) if scores[c] <= float(q[c]) + 1e-9]


def mondrian_quantiles(scores: np.ndarray, y: np.ndarray, alpha: float) -> np.ndarray:
    q = np.zeros(3, dtype=np.float64)
    for c in range(3):
        s = np.sort(scores[y == c])
        n = len(s)
        k = int(np.ceil((n + 1) * (1 - alpha)))
        q[c] = float(s[min(k, n) - 1]) if k <= n else 1.0
    return q


def _jet(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * x - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def cam_overlay(im: Image.Image, features: np.ndarray, weights: np.ndarray, cls: int) -> str:
    """Gradient-free CAM from the last feature map, returned as a data URL.

    For an ensemble, pass a list of feature maps and a list of per-model
    classifier weights; the linear CAM maps are averaged before normalisation.
    """
    if isinstance(features, (list, tuple)):
        wlist = list(weights) if isinstance(weights, (list, tuple)) else [weights] * len(features)
        maps = []
        for feat, w in zip(features, wlist):
            maps.append(np.tensordot(
                np.asarray(w[cls], dtype=np.float32),
                np.asarray(feat, dtype=np.float32),
                axes=(0, 0),
            ))
        cam = np.mean(maps, axis=0)
    else:
        cam = np.tensordot(
            np.asarray(weights[cls], dtype=np.float32),
            np.asarray(features, dtype=np.float32),
            axes=(0, 0),
        )
    cam = np.maximum(cam, 0.0)
    lo, hi = float(cam.min()), float(cam.max())
    if hi > lo + 1e-8:
        cam = (cam - lo) / (hi - lo)
    else:
        cam = np.zeros_like(cam)
    cam_small = Image.fromarray(cam.astype(np.float32), mode="F")
    cam_big = np.asarray(cam_small.resize((320, 320), Image.BILINEAR), dtype=np.float32)
    base = im.convert("RGB").resize((320, 320), Image.BILINEAR)
    base_arr = np.asarray(base, dtype=np.float32)
    heat = _jet(cam_big).astype(np.float32)
    alpha = 0.42
    out = base_arr * (1.0 - alpha) + heat * alpha
    out_im = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    out_im.save(buf, format="JPEG", quality=82, optimize=True)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class CXRService:
    """Loads model_manifest.json + one or more ONNX models + CAM weights."""

    def __init__(self, service_dir: str | Path | None = None, strict_startup: bool = True):
        self.dir = Path(service_dir) if service_dir else Path(__file__).resolve().parent
        self.manifest_path = self.dir / "model_manifest.json"
        if not self.manifest_path.exists():
            raise FileNotFoundError(
                f"缺少 {self.manifest_path}；请先运行 python cxr-tri/export_service.py 或 make service-assets"
            )
        self.manifest: dict[str, Any] = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.labels = list(self.manifest.get("labels", LABELS))
        self.alpha = float(self.manifest.get("alpha", 0.1))
        self.q = np.asarray(self.manifest["q"], dtype=np.float64)
        self.tau = float(self.manifest["tau"])
        model_entries = self.manifest.get("models")
        if not model_entries:
            onnx_name = self.manifest.get("onnx")
            if not onnx_name:
                raise RuntimeError("model_manifest.json 缺少 onnx/models 配置")
            model_entries = [{
                "onnx": onnx_name,
                "sha256": self.manifest.get("onnx_sha256"),
            }]
        self.model_entries = list(model_entries)
        self.sessions = []
        digests = []
        for entry in self.model_entries:
            onnx_rel = entry.get("onnx")
            if not onnx_rel:
                raise RuntimeError("models 条目缺少 onnx 路径")
            onnx_path = self.dir / onnx_rel
            if not onnx_path.exists():
                raise FileNotFoundError(f"缺少服务 ONNX 模型 {onnx_path}；请先运行 export_service.py")
            digest = hashlib.sha256(onnx_path.read_bytes()).hexdigest()
            expected_sha = entry.get("sha256")
            if expected_sha and digest != expected_sha:
                raise RuntimeError(f"服务 ONNX {onnx_rel} 与 model_manifest.json 的 sha256 不一致")
            digests.append(digest)
            session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            out_names = [o.name for o in session.get_outputs()]
            for name in ("logits", "features"):
                if name not in out_names:
                    raise RuntimeError(f"服务 ONNX {onnx_rel} 缺少输出 {name}: {out_names}")
            self.sessions.append(session)
        self.ensemble_size = len(self.sessions)
        if self.ensemble_size == 1:
            self.onnx_sha256 = digests[0]
        else:
            self.onnx_sha256 = hashlib.sha256("".join(digests).encode("ascii")).hexdigest()
        cam_path = self.dir / self.manifest.get("cam_weights", "cam_weights.npy")
        if not cam_path.exists():
            raise FileNotFoundError(f"缺少 CAM 权重 {cam_path}；请先运行 export_service.py")
        cam_all = np.load(cam_path)
        if cam_all.ndim == 3:
            if cam_all.shape[0] != self.ensemble_size:
                raise RuntimeError(
                    f"CAM 权重数量 {cam_all.shape[0]} 与模型数量 {self.ensemble_size} 不一致"
                )
            self.cam_weights = [cam_all[i] for i in range(self.ensemble_size)]
        else:
            self.cam_weights = [cam_all] * self.ensemble_size
        self.samples = list(self.manifest.get("samples", []))
        self.startup_selfcheck: dict[str, Any] = {"ok": False, "n": 0}
        if strict_startup:
            self.verify_fixtures()

    def _infer(self, arr: np.ndarray) -> tuple[np.ndarray, list[np.ndarray], list[np.ndarray], float]:
        t0 = time.perf_counter()
        logit_list = []
        features = []
        for session in self.sessions:
            input_name = session.get_inputs()[0].name
            outputs = session.run(["logits", "features"], {input_name: arr})
            logit_list.append(np.asarray(outputs[0], dtype=np.float64)[0])
            features.append(np.asarray(outputs[1])[0])
        infer_ms = (time.perf_counter() - t0) * 1000.0
        logits = np.mean(logit_list, axis=0)
        per_model_probs = [softmax(z) for z in logit_list]
        return softmax(logits), features, per_model_probs, infer_ms

    def predict_image(self, im: Image.Image, include_cam: bool = True) -> dict[str, Any]:
        t0 = time.perf_counter()
        arr = preprocess(im)
        probs, features, per_model_probs, infer_ms = self._infer(arr)
        pred = int(np.argmax(probs))
        if self.ensemble_size > 1:
            ensemble_variance: float | None = float(np.var([pm[pred] for pm in per_model_probs]))
            ensemble_variance_available = True
        else:
            ensemble_variance = None
            ensemble_variance_available = False
        pset = conformal_set(probs, self.q)
        empty = len(pset) == 0
        if empty:
            pset_service = [pred]
        else:
            pset_service = pset
        if empty:
            decision = "uncertain"
        elif len(pset_service) == 1:
            decision = "negative" if pset_service[0] == 0 else "positive"
        else:
            decision = "uncertain"
        abnormal_probability = float(probs[1] + probs[2])
        tau_positive = abnormal_probability >= self.tau
        cam_ms = 0.0
        cam_b64 = None
        if include_cam:
            tc = time.perf_counter()
            cam_b64 = cam_overlay(im, features, self.cam_weights, pred)
            cam_ms = (time.perf_counter() - tc) * 1000.0
        total_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "probabilities": {self.labels[c]: round(float(probs[c]), 6) for c in range(3)},
            "prediction": self.labels[pred],
            "prediction_index": pred,
            "prediction_set": [self.labels[c] for c in pset_service],
            "conformal_set_empty": empty,
            "empty_set_fallback": empty,
            "decision": decision,
            "referral": "manual_review" if decision == "uncertain" else "none",
            "abnormal_probability": round(abnormal_probability, 6),
            "tau": self.tau,
            "tau_decision": "positive" if tau_positive else "negative",
            "tau_conflict": bool(
                tau_positive != (decision == "positive")
            ),
            "alpha": self.alpha,
            "cam_base64": cam_b64,
            "cam_class": self.labels[pred],
            "ensemble_variance": None if ensemble_variance is None else round(ensemble_variance, 6),
            "ensemble_variance_available": ensemble_variance_available,
            "ensemble_size": self.ensemble_size,
            "latency_ms": round(total_ms, 2),
            "inference_ms": round(infer_ms, 2),
            "cam_ms": round(cam_ms, 2),
            "model": {
                "name": self.manifest.get("model"),
                "onnx_sha256": self.onnx_sha256,
                "image_size": IMAGE_SIZE,
                "ensemble_size": self.ensemble_size,
            },
            "disclaimer": DISCLAIMER,
        }

    def predict_bytes(self, data: bytes, include_cam: bool = True) -> dict[str, Any]:
        im = decode_image(data)
        return self.predict_image(im, include_cam=include_cam)

    def verify_fixtures(self) -> dict[str, Any]:
        exp_path = self.dir / self.manifest.get("expected", "expected.json")
        if not exp_path.exists():
            raise FileNotFoundError(f"缺少启动自检记录 {exp_path}；请重新运行 export_service.py")
        expected = json.loads(exp_path.read_text(encoding="utf-8"))
        items = expected.get("items", [])
        if len(items) != 3:
            raise RuntimeError(f"启动自检需要 3 张固定样例，当前 {len(items)} 张")
        tol = float(expected.get("tol", 2e-4))
        max_diff = 0.0
        checked = []
        for item in items:
            fpath = self.dir / item["file"]
            if not fpath.exists():
                raise FileNotFoundError(f"缺少启动自检样例 {fpath}")
            result = self.predict_bytes(fpath.read_bytes(), include_cam=False)
            exp_probs = item["probabilities"]
            got_probs = [result["probabilities"][lbl] for lbl in self.labels]
            diff = max(abs(float(a) - float(b)) for a, b in zip(got_probs, exp_probs))
            max_diff = max(max_diff, diff)
            mismatches = []
            if diff > tol:
                mismatches.append(f"prob diff {diff:.6g} > {tol}")
            for key, expected_key in (
                ("prediction", "prediction"),
                ("prediction_set", "prediction_set"),
                ("empty_set_fallback", "empty_set_fallback"),
                ("decision", "decision"),
                ("tau_decision", "tau_decision"),
            ):
                if result[key] != item[expected_key]:
                    mismatches.append(f"{key}: {result[key]!r} != {item[expected_key]!r}")
            if mismatches:
                raise RuntimeError(
                    f"启动自检失败 {item.get('file')}: " + "; ".join(mismatches)
                )
            checked.append({"file": item["file"], "ok": True, "max_abs_prob_diff": round(diff, 8)})
        self.startup_selfcheck = {
            "ok": True,
            "n": len(items),
            "max_abs_prob_diff": round(max_diff, 8),
            "tolerance": tol,
            "items": checked,
        }
        return self.startup_selfcheck

    def public_info(self) -> dict[str, Any]:
        samples = []
        for s in self.samples:
            fn = Path(s["file"]).name
            samples.append({
                "file": s["file"],
                "name": s.get("name", fn),
                "label": int(s.get("label", 0)),
                "label_name": self.labels[int(s.get("label", 0))],
                "url": "/samples/" + fn,
            })
        return {
            "model": self.manifest.get("model"),
            "onnx_sha256": self.onnx_sha256,
            "labels": self.labels,
            "image_size": IMAGE_SIZE,
            "alpha": self.alpha,
            "q": [float(x) for x in self.q],
            "q_source": self.manifest.get("q_source"),
            "q_calibration": self.manifest.get("q_calibration"),
            "tau": self.tau,
            "tau_source": self.manifest.get("tau_source"),
            "tau_metrics": self.manifest.get("tau_metrics"),
            "samples": samples,
            "ensemble_size": self.ensemble_size,
            "ensemble_variance": (
                "per-class probability variance across ensemble members"
                if self.ensemble_size > 1 else "unavailable_single_model"
            ),
            "ensemble_variance_available": self.ensemble_size > 1,
            "startup_selfcheck": self.startup_selfcheck,
            "max_upload_bytes": MAX_IMAGE_BYTES,
            "disclaimer": DISCLAIMER,
        }
