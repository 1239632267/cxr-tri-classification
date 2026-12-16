# -*- coding: utf-8 -*-
"""胸部 X 线三分类项目：按阶段一键运行全部流水线。

用法（在仓库根目录）：
    python cxr-tri/run_pipeline.py all
    python cxr-tri/run_pipeline.py data train eval extras figures service-assets test smoke
    python cxr-tri/run_pipeline.py --list

默认使用当前解释器（即你在 Makefile 里传入的 PY）。每个步骤在关键产物已存在时
自动跳过，避免重复训练；设置环境变量 CXR_FORCE=1 可强制全部重跑。
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

TRI = Path(__file__).resolve().parent
WS = TRI.parent
sys.path.insert(0, str(TRI))
from cxr_config import ORIG, RAW, resolve_image  # noqa: E402

EXP = TRI / "experiments"
MAN = TRI / "manifests"


def _exists(*paths: Path) -> bool:
    return all(p.exists() for p in paths)


def _dev_folds_usable() -> bool:
    csv_path = MAN / "frozen_v2" / "dev_folds_v2.csv"
    if not csv_path.exists():
        return False
    try:
        with open(csv_path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                return os.path.exists(resolve_image(row))
    except Exception:
        return False
    return False


def _p6_weights_done() -> bool:
    reps = int(os.environ.get("CXR_REPS", "3"))
    folds = int(os.environ.get("CXR_FOLDS", "5"))
    weights = EXP / "p6_formal" / "weights"
    if not (EXP / "p6_formal" / "summary.json").exists():
        return False
    return all((weights / f"formal_r{r}_f{k}.pt").exists() for r in range(reps) for k in range(folds))


def _service_assets_done() -> bool:
    manifest_path = TRI / "service" / "model_manifest.json"
    if not _exists(manifest_path, TRI / "service" / "expected.json", TRI / "service" / "cam_weights.npy"):
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        models = manifest.get("models", [])
        if not models and not manifest.get("onnx"):
            return False
        for entry in models:
            if not (TRI / "service" / entry["onnx"]).exists():
                return False
        return bool(models or (TRI / "service" / manifest["onnx"]).exists())
    except Exception:
        return False


STEPS = [
    # ---------------- data ----------------
    dict(stage="data", name="prep", script="prep.py", check=lambda: _exists(MAN / "manifest.csv", MAN / "split_summary.json")),
    dict(stage="data", name="source_manifest", script="source_manifest.py", check=lambda: _exists(MAN / "source_manifest.csv")),
    dict(stage="data", name="merge_manifest", script="merge_manifest.py", check=lambda: _exists(MAN / "source_manifest_final.csv")),
    dict(stage="data", name="fix_v2", script="fix_v2.py", check=lambda: _exists(MAN / "frozen_v2" / "manifest_v2.csv", MAN / "frozen_v2" / "dev_folds_v2.csv")),
    dict(stage="data", name="fix_audit_fields", script="fix_audit_fields.py", check=lambda: _exists(MAN / "frozen_v2" / "source_table_v2.csv")),
    # ---------------- train ----------------
    dict(stage="train", name="P6 formal baseline", script="formal_baseline.py", check=_p6_weights_done),
    dict(stage="train", name="P7 multitask", script="p7_multitask.py", check=lambda: _exists(EXP / "p7" / "summary.json")),
    dict(stage="train", name="P8 regularization", script="p8_regularization.py", check=lambda: _exists(EXP / "p8" / "summary.json", EXP / "p8" / "corruption.json")),
    dict(stage="train", name="20-epoch convergence", script="conv20.py", check=lambda: _exists(EXP / "robustness" / "conv20.json")),
    # ---------------- eval ----------------
    dict(stage="eval", name="S1/S2 calibration+conformal", script="calib_conformal.py", check=lambda: _exists(EXP / "calib_conformal" / "artifacts.json", EXP / "calib_conformal" / "logits_test.npy")),
    dict(stage="eval", name="S3 one-shot test", script="test_eval.py", check=lambda: _exists(EXP / "calib_conformal" / "test_eval.json", EXP / "calib_conformal" / "predictions_test.csv")),
    dict(stage="eval", name="P9 ensemble", script="ensemble_eval.py", check=lambda: _exists(EXP / "p9_ensemble" / "summary.json")),
    dict(stage="eval", name="3-rep corruption", script="corruption_eval.py", check=lambda: _exists(EXP / "robustness" / "corruption_p6_3rep.json")),
    dict(stage="eval", name="Input ablation (same samples)", script="arms_same.py", check=lambda: _exists(EXP / "frozen_v2_results_norm" / "same_sample_summary.json")),
    dict(stage="eval", name="Low-margin sensitivity", script="lm_sensitivity.py", check=lambda: _exists(EXP / "frozen_v2_results_norm" / "low_margin_sensitivity.json")),
    dict(stage="eval", name="S4 occlusion", script="occl_train.py", check=lambda: _exists(EXP / "occl" / "summary.json")),
    dict(stage="eval", name="CAM mechanism", script="mechanism_probe.py", check=lambda: _exists(EXP / "mechanism" / "summary.json")),
    dict(stage="eval", name="Source strata", script="source_strat.py", check=lambda: _exists(EXP / "source_strat.json")),
    # ---------------- extras ----------------
    dict(stage="extras", name="P13 SSL pretrain", script="ssl_contrast.py", check=lambda: _exists(EXP / "ssl" / "ssl_encoder.pt")),
    dict(stage="extras", name="P13 SSL probe", script="ssl_probe.py", check=lambda: _exists(EXP / "ssl" / "ssl_probe.json")),
    dict(stage="extras", name="P15 distill (teacher+student)", script="distill_onnx.py", check=lambda: _exists(EXP / "distill" / "teacher_probs.npy", EXP / "distill" / "student.onnx")),
    dict(stage="extras", name="P14 EDL train", script="edl_train.py", check=lambda: _exists(EXP / "edl" / "report_e2e.json")),
    dict(stage="extras", name="P14 EDL uncertainty", script="edl_uq.py", check=lambda: _exists(EXP / "edl" / "report.json")),
    dict(stage="extras", name="P15 student finish", script="distill_finish.py", check=lambda: _exists(EXP / "distill" / "report.json")),
    dict(stage="extras", name="R320 train", script="train_r320.py", check=lambda: _exists(EXP / "r320" / "summary.json")),
    dict(stage="extras", name="R320 probe", script="probe_r320.py", check=lambda: _exists(EXP / "r320" / "probe.json")),
    dict(stage="extras", name="160 rebase probe", script="probe_rebase160.py", check=lambda: _exists(EXP / "r320" / "probe_base160.json")),
    # ---------------- figures ----------------
    dict(stage="figures", name="ROC/confusion/CAM figures", script="fig_make.py", check=lambda: _exists(EXP / "fig_roc.png", EXP / "fig_confusion.png", EXP / "fig_cam.png")),
    dict(stage="figures", name="Ablation/corruption figures", script="fig_make_extra.py", check=lambda: _exists(EXP / "fig_ablation.png", EXP / "fig_corruption_p8.png", EXP / "figures_extra.json")),
    # ---------------- service assets ----------------
    dict(stage="service-assets", name="Export service assets", script="export_service.py",
         check=_service_assets_done),
    # ---------------- tests (always run) ----------------
    dict(stage="test", name="Unit tests", argv=["-m", "unittest", "discover", "-s", "tests", "-v"], always=True),
    dict(stage="smoke", name="HTTP smoke test", argv=["smoke_predict.py"], always=True),
]

STAGE_ORDER = ["data", "train", "eval", "extras", "figures", "service-assets", "test", "smoke"]


def _step_cmd(step: dict) -> list[str]:
    if "argv" in step:
        return [sys.executable, *step["argv"]]
    return [sys.executable, str(TRI / step["script"]), *step.get("args", [])]


def _should_run(step: dict, force: bool) -> bool:
    if step.get("always") or force:
        return True
    check = step.get("check")
    return not (check and check())


def _run_stage(stage: str, force: bool, dry: bool) -> int:
    steps = [s for s in STEPS if s["stage"] == stage]
    for i, step in enumerate(steps, 1):
        if not _should_run(step, force):
            print(f"[{stage} {i}/{len(steps)}] SKIP  {step['name']} (产物已存在)", flush=True)
            continue
        if stage == "data" and not os.path.isdir(RAW):
            print(f"ERROR: 原始数据目录不存在: {RAW}\n"
                  "请设置 CXR_RAW 指向 Lung X-Ray Image/Lung X-Ray Image 目录（内含 Normal 等三个子目录）。", flush=True)
            return 2
        if stage in ("train", "eval", "extras") and not os.path.isdir(ORIG):
            print(f"WARNING: 肺部掩膜/溯源数据集目录不存在: {ORIG}\n"
                  "依赖掩膜的步骤（P7 ROI/full、arms_same、occl、mechanism、R320 probe）会失败；"
                  "请设置 CXR_ORIG。", flush=True)
        cmd = _step_cmd(step)
        print(f"[{stage} {i}/{len(steps)}] RUN   {step['name']} :: {' '.join(cmd[1:])}", flush=True)
        if dry:
            continue
        t0 = time.time()
        rc = subprocess.run(cmd, cwd=str(TRI), env=os.environ.copy()).returncode
        print(f"[{stage} {i}/{len(steps)}] {'OK' if rc == 0 else 'FAIL'}  {step['name']} ({time.time() - t0:.1f}s)", flush=True)
        if rc != 0:
            return rc
    return 0


def main(argv: list[str]) -> int:
    force = os.environ.get("CXR_FORCE") == "1"
    dry = "--dry-run" in argv
    argv = [a for a in argv if a != "--dry-run"]
    if "--list" in argv:
        for stage in STAGE_ORDER:
            print(f"{stage}:")
            for s in STEPS:
                if s["stage"] == stage:
                    print("  -", s["name"])
        return 0
    wanted = argv or ["all"]
    stages: list[str] = []
    for w in wanted:
        if w == "all":
            stages.extend(STAGE_ORDER)
        elif w in STAGE_ORDER:
            stages.append(w)
        else:
            print(f"未知阶段: {w}（可选: all, {', '.join(STAGE_ORDER)}）", flush=True)
            return 2
    # 去重且保序
    stages = list(dict.fromkeys(stages))
    print(f"pipeline stages: {', '.join(stages)}; python={sys.executable}", flush=True)
    t0 = time.time()
    for stage in stages:
        rc = _run_stage(stage, force, dry)
        if rc != 0:
            return rc
    print(f"ALL DONE in {time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
