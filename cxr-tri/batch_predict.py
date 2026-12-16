# -*- coding: utf-8 -*-
"""Batch inference with the same engine/preprocessing as the FastAPI service."""
from __future__ import annotations

import argparse
import base64
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_images(inputs: list[str]):
    seen = set()
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            for f in sorted(p.rglob("*")):
                if f.is_file() and f.suffix.lower() in EXTS:
                    rp = f.resolve()
                    if rp not in seen:
                        seen.add(rp)
                        yield rp
        elif p.is_file():
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                yield rp
        else:
            print(f"跳过不存在路径: {item}", file=sys.stderr, flush=True)


def save_cam(data_url: str, dst: Path) -> None:
    raw = base64.b64decode(data_url.split(",", 1)[1])
    dst.write_bytes(raw)


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch prediction (CSV output)")
    ap.add_argument("inputs", nargs="+", help="图像文件或目录（目录递归）")
    ap.add_argument("--out", required=True, help="输出 CSV 路径")
    ap.add_argument("--cam-dir", default=None, help="若指定，则输出 CAM 叠加图到该目录")
    ap.add_argument("--service-dir", default=None)
    args = ap.parse_args()

    from service.engine import CXRService

    engine = CXRService(service_dir=args.service_dir, strict_startup=True)
    files = list(iter_images(args.inputs))
    if not files:
        raise SystemExit("没有找到图像文件")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cam_dir = Path(args.cam_dir) if args.cam_dir else None
    if cam_dir:
        cam_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "filename", "error", "prediction",
        "prob_Normal", "prob_Lung_Opacity", "prob_Viral_Pneumonia",
        "abnormal_probability", "decision", "prediction_set", "tau_decision",
        "referral", "latency_ms", "inference_ms", "cam_file",
    ]
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for i, fp in enumerate(files, 1):
            row = {"filename": str(fp), "error": ""}
            try:
                res = engine.predict_bytes(fp.read_bytes(), include_cam=cam_dir is not None)
                probs = res["probabilities"]
                row.update({
                    "prediction": res["prediction"],
                    "prob_Normal": probs["Normal"],
                    "prob_Lung_Opacity": probs["Lung_Opacity"],
                    "prob_Viral_Pneumonia": probs["Viral_Pneumonia"],
                    "abnormal_probability": res["abnormal_probability"],
                    "decision": res["decision"],
                    "prediction_set": ";".join(res["prediction_set"]),
                    "tau_decision": res["tau_decision"],
                    "referral": res["referral"],
                    "latency_ms": res["latency_ms"],
                    "inference_ms": res["inference_ms"],
                    "cam_file": "",
                })
                if cam_dir and res.get("cam_base64"):
                    cam_path = cam_dir / (fp.stem + "_cam.jpg")
                    save_cam(res["cam_base64"], cam_path)
                    row["cam_file"] = str(cam_path)
            except Exception as exc:  # noqa: BLE001
                row["error"] = str(exc)[:300]
            w.writerow(row)
            if i % 100 == 0:
                print(f"processed {i}/{len(files)}", flush=True)
    print(json.dumps({"n": len(files), "out": str(out_path), "cam_dir": str(cam_dir) if cam_dir else None},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
