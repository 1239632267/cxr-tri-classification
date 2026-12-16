# 胸部 X 线三分类项目 — 一键复现
# 用法（仓库根目录）：
#   make all                     # data + train + eval + extras + figures + service-assets + test + smoke
#   make data / train / eval ... # 只跑某一阶段
#   make PY=.venv-cxr/Scripts/python.exe all
# 环境变量：CXR_RAW（原始图像目录）、CXR_ORIG（官方掩膜/metadata 目录）、CXR_FORCE=1（强制重跑）。
# 已存在的产物会自动跳过；全新仓库运行 make all 会从零训练全部模型（需要 GPU，耗时较长，见 README）。

ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python.exe
else
PY ?= .venv/bin/python
endif

export PYTHONUTF8 ?= 1
export PYTHONIOENCODING ?= utf-8

.PHONY: all data train eval extras figures service-assets test smoke serve help

all:
	$(PY) cxr-tri/run_pipeline.py all

data:
	$(PY) cxr-tri/run_pipeline.py data

train:
	$(PY) cxr-tri/run_pipeline.py train

eval:
	$(PY) cxr-tri/run_pipeline.py eval

extras:
	$(PY) cxr-tri/run_pipeline.py extras

figures:
	$(PY) cxr-tri/run_pipeline.py figures

service-assets:
	$(PY) cxr-tri/run_pipeline.py service-assets

test:
	$(PY) cxr-tri/run_pipeline.py test

smoke:
	$(PY) cxr-tri/run_pipeline.py smoke

serve:
	$(PY) cxr-tri/serve_predict.py --host 127.0.0.1 --port 8000

help:
	$(PY) cxr-tri/run_pipeline.py --list
