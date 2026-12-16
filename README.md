# 胸部 X 线三分类项目（Normal / Lung_Opacity / Viral_Pneumonia）

基于公开胸部 X 线数据的**研究/教学用**三分类项目：从数据审计、5 折 × 3 重复训练、置信校准与保形预测、鲁棒性与消融实验，到 DenseNet121 教师集成的 ONNX 演示服务和 FastAPI + 网页前端，提供可复现流水线与完整文档。

> **重要声明**：本项目不是医疗器械，不用于临床诊断或治疗决策；模型仅在公开的胸部 X 线数据（3,475 张）上训练与验证，尚无外部多中心验证，标签审核也未完成。任何实际应用都必须经过独立伦理、监管、临床与数据安全审查。

## 关键结果（最新版文档 v1.4 / 方案 v3.8）

| 项目 | 结果 |
| --- | --- |
| 正式基线 P6（DenseNet121，5 折 × 3 重复，dev 2,431 张） | 宏平均 AUC 0.9846 ± 0.0046（重复均值 ± 标准差） |
| 一次性 test 评估（S3，n=520，仅使用一次） | 宏平均 AUC 0.9851，95% CI [0.9771, 0.9919]；准确率 0.9154；宏 F1 0.9173；覆盖率 0.9058 |
| 保形预测（Mondrian APS，α=0.10，校准集 n=261/261） | 测试覆盖率 0.9058，平均预测集 1.223，空集率 0.0692 |
| 演示服务模型（DenseNet121 教师 5 折集成 ONNX） | 5 个模型合计约 141 MB；CPU 单图 0.10–0.17 s；校准集准确率 0.9349、平均最高概率 0.929（蒸馏学生仍保留在 `distill/` 作为对比） |
| 消融 P7（多任务） / P8（强增强与正则） | 均未显示显著稳定提升（CI 均含 0）；P8 的 RandAugment 显著提升退化鲁棒性（MRER 2.36→1.69），但牺牲部分干净准确率 |

完整数值、置信区间、局限与未决项见：

- `胸部X线三分类项目_结题报告_v1.4.docx` / `.pdf`
- `胸部X线三分类项目_进阶技术方案_v3.8.docx` / `.pdf`
- `胸部X线三分类_项目总结_提交版_v1.4.docx` / `.pdf`
- `胸部X线三分类_项目自检报告_v1.1.docx` / `.pdf`
- `追加实验记录_v1.0.docx` / `.pdf`、`Grad-CAM分辨率与特征层对照_320+denseblock3_v1.0.docx` / `.pdf`

## 目录结构

```
.
├── Makefile                     # make all 一键复现入口
├── README.md
├── requirements.txt             # 推理/服务/测试依赖
├── requirements-train.txt       # 训练与全部实验依赖（含 torch/torchvision）
├── cxr-tri/
│   ├── cxr_config.py            # 统一路径配置（CXR_WS / CXR_RAW / CXR_ORIG）
│   ├── run_pipeline.py          # 分阶段流水线，支持断点续跑（已有产物跳过）与 CXR_FORCE=1
│   ├── prep.py ... fix_v2.py    # 数据划分、来源对齐、冻结清单 frozen_v2
│   ├── formal_baseline.py       # P6 正式基线（DenseNet121）
│   ├── p7_multitask.py          # P7 多任务/掩膜分支
│   ├── p8_regularization.py     # P8 强增强/正则与退化鲁棒性
│   ├── calib_conformal.py       # S1/S2 温度校准 + Mondrian APS 保形
│   ├── test_eval.py             # S3 一次性 test 评估
│   ├── conv20.py / arms_same.py / corruption_eval.py / occl_train.py ...
│   ├── ssl_contrast.py / edl_*.py / distill_*.py / train_r320.py ...  # 追加实验
│   ├── service/                 # FastAPI 应用、前端静态页、ONNX 与校准资产
│   ├── serve_predict.py         # 启动演示服务（FastAPI + uvicorn）
│   ├── batch_predict.py         # 复用同一 engine 的 CSV 批量推理
│   ├── smoke_predict.py         # 真实进程 HTTP 冒烟测试
│   ├── tests/                   # API 与模型一致性单元测试
│   ├── export_service.py        # 导出教师集成 ONNX、校准参数、前端样例与 expected.json
│   └── manifests/
│       ├── orig_link.csv        # 已核验的原始图像溯源映射（随仓库提交）
│       └── frozen_v2/           # 由 make data 生成（不提交，包含本机绝对路径）
└── data/raw/                    # 原始数据（不提交，自行准备或通过环境变量指定）
```

`cxr-tri/experiments/`（模型权重、OOF、日志、图表源文件）不纳入 Git，运行 `make all` 会重建；`cxr-tri/service/` 下的部署资产（`models/teacher_r0_f{0..4}.onnx`、校准参数、样例图）随仓库提交，方便直接启动前端演示。

## 环境与数据准备

已在 **Windows 11 + Python 3.12 + PyTorch 2.5.1、ONNX Runtime 1.17.0** 上验证。GPU 训练建议使用 CUDA 12.1 版 PyTorch。

```powershell
# 在仓库根目录
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
# 若要训练/复现全部实验，再安装（示例为 NVIDIA CUDA 12.1；CPU 可去掉 index-url）
.venv\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
```

Linux/macOS 将 `.venv\Scripts\python.exe` 替换为 `.venv/bin/python` 即可。

### 数据集

1. **原始训练数据**（必需）：Lung X-Ray Image 数据集，目录下应含 `Normal/`、`Lung_Opacity/`、`Viral Pneumonia/` 三个类别子目录（共 3,475 张图像）。已内置搜索路径：`data/raw/Lung X-Ray Image/Lung X-Ray Image/`、`data/raw/`，或通过环境变量指定：

```powershell
$env:CXR_RAW = "D:\data\Lung X-Ray Image\Lung X-Ray Image"
```

2. **官方掩膜与 metadata**（可选但强烈建议，用于掩膜分支、遮挡实验、CAM 机制分析与 R320 实验）：COVID-19 Radiography Database 目录结构（`Normal/`、`Lung_Opacity/`、`Viral Pneumonia/` 下的 `images/`、`masks/`、`*.metadata.xlsx` 等），默认搜索 `data/raw/COVID-19_Radiography_Dataset/`，或用环境变量指定：

```powershell
$env:CXR_ORIG = "D:\data\COVID-19_Radiography_Dataset"
```

缺少 `CXR_ORIG` 时，P7 的 ROI/full 分支、`arms_same`、`occl_train`、`mechanism_probe`、`probe_r320`/`probe_rebase160` 会失败；其余步骤仍可运行。

`manifests/orig_link.csv` 是原始图像与官方来源的一对一映射（经过 hamming/corr 匹配与人工阈值审计），已随仓库提交；`cxr-tri/match_source*.py` 保留用于审计复现。**复现 `make data` 不需要重新运行来源匹配**，`merge_manifest.py` 直接消费该文件。

## 一键复现

```powershell
# 若 make 未安装：Windows 可安装 ezwinports.make / MSYS2 / Chocolatey 的 make
make all
```

`make all` 依次执行 `data → train → eval → extras → figures → service-assets → test → smoke`。每个步骤在关键产物已存在时自动跳过（`CXR_FORCE=1` 强制全部重跑），因此当前工作区可直接用 `make all` 做快速验收；全新的干净仓库第一次运行会从零训练全部模型。

只跑部分阶段：

```powershell
make data
make train
make eval
make figures
make service-assets
make test
make smoke
```

也可以不用 make：

```powershell
.venv\Scripts\python.exe cxr-tri/run_pipeline.py all
.venv\Scripts\python.exe cxr-tri/run_pipeline.py data train eval figures service-assets test smoke
.venv\Scripts\python.exe cxr-tri/run_pipeline.py --dry-run all
```

> 全量训练耗时较长，主要计算量：P6 15 个 DenseNet121 模型（本机 RTX 4060 Laptop 8GB 实测约 1,059 秒）；`extras` 中的 SSL 预训练（60 epochs）、EDL、蒸馏与 R320 从零训练会显著增加总时长，且 `extras` 不属于核心主线。只想快速核验当前仓库可用：
>
> ```powershell
> .venv\Scripts\python.exe cxr-tri/run_pipeline.py data train eval figures service-assets test smoke
> ```

### 阶段、脚本与产物

| 阶段 | 主要脚本（按顺序） | 关键产物 |
| --- | --- | --- |
| data | `prep.py` → `source_manifest.py` → `merge_manifest.py` → `fix_v2.py` → `fix_audit_fields.py` | `manifests/frozen_v2/{manifest_v2,dev_folds_v2,calib_v2,test_v2}.csv`、`source_table_v2.csv`、`split_summary_v2.json` |
| train | `formal_baseline.py` → `p7_multitask.py` → `p8_regularization.py` → `conv20.py` | `experiments/p6_formal/`（15 个权重 + OOF + summary）、`p7/`、`p8/`、`robustness/conv20.json` |
| eval | `calib_conformal.py` → `test_eval.py` → `ensemble_eval.py` → `corruption_eval.py` → `arms_same.py` → `lm_sensitivity.py` → `occl_train.py` → `mechanism_probe.py` → `source_strat.py` | `calib_conformal/{artifacts.json,test_eval.json,predictions_test.csv}`、`p9_ensemble/`、`robustness/corruption_p6_3rep.json`、`frozen_v2_results_norm/`、`occl/`、`mechanism/`、`source_strat.json` |
| extras | `ssl_contrast.py` → `ssl_probe.py`；`distill_onnx.py` → `edl_train.py` → `edl_uq.py` → `distill_finish.py`；`train_r320.py` → `probe_r320.py` → `probe_rebase160.py` | `ssl/`、`distill/`（学生模型 + ONNX + `teacher_probs.npy`）、`edl/`、`r320/` |
| figures | `fig_make.py` → `fig_make_extra.py` | `experiments/fig_{roc,confusion,cam,ablation,corruption_p8}.png`、`figures*.json` |
| service-assets | `export_service.py` | `service/{models/teacher_r0_f*.onnx,cam_weights.npy,model_manifest.json,expected.json,fixtures/}` |
| test | `python -m unittest discover -s tests -v` | 11 项单元/接口测试通过 |
| smoke | `smoke_predict.py` | 启动真实 uvicorn 进程，检查 `/health`、页面、`/info`、3 张样例 `/predict`、`/predict_batch` 后退出 |

注意：旧文件 `experiments/robustness/corruption.json` 是早期脚本把 3 个重复误用同一折号产生的错误结果，已标记为 `SUPERSEDED.md`；当前报告与自检统一使用 `p8/corruption.json`（none 臂）和修正后的 `robustness/corruption_p6_3rep.json`。

关键环境变量：

- `CXR_WS`：工作区根目录（默认 `cxr-tri` 的上一级）
- `CXR_RAW`：原始图像根目录；`CXR_ORIG`：官方掩膜/metadata 根目录
- `CXR_EPOCHS` / `CXR_REPS` / `CXR_FOLDS`：P6 训练轮数、重复数、折数（默认 10 / 3 / 5）
- `P8_ARMS`：P8 要训练的臂（默认 `randaug,fact,mixstyle`）；`P8_CORRUPTION=0/1`
- `CXR_FORCE=1`：忽略已有产物强制重跑

## FastAPI 演示服务与前端

启动（默认自动打开浏览器；服务器只监听 `127.0.0.1:8000`）：

```powershell
make serve
# 或
.venv\Scripts\python.exe cxr-tri/serve_predict.py --host 127.0.0.1 --port 8000 --no-browser
```

打开 <http://127.0.0.1:8000/>：页面支持拖拽/选择图片上传，也可一键使用内置 3 张样例（Normal、Lung_Opacity、Viral_Pneumonia）。页面展示：

- 三分类概率条、单标签预测 `prediction`；
- 保形预测集合 `prediction_set`、三元决策 `decision`（negative / positive / uncertain）及 `referral`；
- 异常概率 `abnormal_probability` 与阈值分诊结果 `tau_decision`；
- Grad-CAM 热图叠加（勾选后可关闭以降低延迟）。

服务启动时会自动用内置样例做 ONNX 与离线金标准输出一致性自检（`/health` 返回 `selfcheck.ok=true`），自检不通过会拒绝启动。

### API

| 方法 | 路径 | 说明 |
| --- | --- | --- |
| GET | `/` | 网页前端 |
| GET | `/health` | 健康检查 + 启动自检 |
| GET | `/info` | 模型、校准参数、保形配置、端点与免责声明 |
| POST | `/predict` | 单图预测；`multipart/form-data` 上传字段 `file`，或直接发送图片原始字节（`Content-Type: image/*` 或 `application/octet-stream`）；`include_cam=true/false` 控制是否返回 CAM |
| POST | `/predict_batch` | 多图预测，`files` 字段可重复；返回每张图的预测与可选 CAM |
| GET | `/examples`、`/examples/{name}` | 内置样例列表与样例图下载 |

示例（PowerShell 7）：

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/health
Invoke-RestMethod -Uri http://127.0.0.1:8000/info
Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/predict?include_cam=true" `
  -Form @{ file = Get-Item "cxr-tri/service/fixtures/sample_1_lung_opacity.jpg" }
```

```bash
curl -s -F "file=@cxr-tri/service/fixtures/sample_1_lung_opacity.jpg" \
     "http://127.0.0.1:8000/predict" | python -m json.tool
```

响应核心字段：

```json
{
  "prediction": "Lung_Opacity",
  "probabilities": {"Normal": 0.010, "Lung_Opacity": 0.981, "Viral_Pneumonia": 0.009},
  "prediction_set": ["Lung_Opacity"],
  "decision": "positive",
  "referral": "none",
  "abnormal_probability": 0.990,
  "tau_decision": "positive",
  "latency_ms": 97.0
}
```

批量推理（与 HTTP 服务共用同一个 `service/engine.py` 预处理、校准与后处理）：

```powershell
.venv\Scripts\python.exe cxr-tri/batch_predict.py cxr-tri/service/fixtures --out outputs/batch.csv
```

当前服务默认使用 P6 主模型 rep0 的 DenseNet121 5 折集成（5 个 ONNX，各约 28.2 MB，合计约 141 MB），5 个成员的 logits 取平均后经温度校准；保形 q 与异常阈值 tau 在 calib_v2 上重新拟合（见 `service/model_manifest.json`）。校准集 n=522 准确率 0.9349、平均最高概率 0.929。需要更大集成时可用 `.venv\Scripts\python.exe cxr-tri/export_service.py --reps 0,1,2` 导出 15 模型集成（体积与 CPU 延迟近似线性增加）；蒸馏学生模型仅保留在 `distill/` 作轻量对比，不再作为默认服务模型。该演示服务不构成医疗器械，不用于临床诊断。

## 测试

```powershell
make test     # 11 项单元/接口测试：/health、/info、/predict、/predict_batch、无效输入、ONNX 完整性、样例一致等
make smoke    # 真实 uvicorn 进程端到端冒烟
```

## 常见问题

- **`make` 命令不存在**：Windows 本身不带 GNU make，可用 `winget install ezwinports.make`、MSYS2 或 WSL；也可以直接运行 `cxr-tri/run_pipeline.py`（等价于 `make all`）。Makefile 默认使用 `.venv/Scripts/python.exe`，若虚拟环境在别处，用 `make PY=... all`。
- **`python` 指向 Microsoft Store 占位程序**：请显式使用 `.venv\Scripts\python.exe`，Makefile 已默认这样做。
- **CUDA 未启用**：确认安装的是 CUDA 版 PyTorch；`python -c "import torch; print(torch.cuda.is_available())"` 应为 `True`。CPU 上也能跑通，但全量训练会非常慢。
- **`make data` 生成的路径迁移后失效**：manifest 中保存绝对路径；换机器或移动数据后重新运行 `CXR_RAW=... make data`（会按新位置重写清单）。
- **数据/来源审计**：原始来源匹配的阈值依据见结题报告第 4 章与 `审计整改记录_来源匹配与同样本对照_v1.0.pdf`；`link_audit_v2.csv` 记录每个来源匹配状态。
