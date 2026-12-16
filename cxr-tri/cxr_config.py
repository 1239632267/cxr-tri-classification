# -*- coding: utf-8 -*-
"""统一路径配置。

所有脚本通过本模块取工作区与数据根目录，不再依赖作者机器上的绝对路径。
可用环境变量覆盖：

  CXR_WS   工作区根目录（默认：cxr-tri 的上一级，即仓库根目录）
  CXR_RAW  原始胸片数据集目录（内含 Normal / Lung_Opacity / Viral Pneumonia 三个子目录）
  CXR_ORIG COVID-19_Radiography_Dataset 目录（含 *_metadata.xlsx、images/、masks/；
           来源匹配与肺掩膜实验需要，可选）

示例（PowerShell）：
  $env:CXR_RAW  = "D:\\data\\Lung X-Ray Image\\Lung X-Ray Image"
  $env:CXR_ORIG = "D:\\data\\COVID-19_Radiography_Dataset"
"""
from __future__ import annotations

import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
WS = str(Path(os.environ.get("CXR_WS", str(HERE.parent))).resolve())
TRI = str(HERE)


def _first_existing(candidates: list[str]) -> str:
    for c in candidates:
        if c and os.path.isdir(c):
            return str(Path(c).resolve())
    return candidates[0] if candidates else ""


RAW = _first_existing(
    [
        os.environ.get("CXR_RAW", ""),
        os.path.join(WS, "data", "raw", "Lung X-Ray Image", "Lung X-Ray Image"),
        os.path.join(WS, "data", "raw"),
        r"C:\Users\12396\Downloads\archive\Lung X-Ray Image\Lung X-Ray Image",
    ]
)

ORIG = _first_existing(
    [
        os.environ.get("CXR_ORIG", ""),
        os.path.join(WS, "data", "raw", "COVID-19_Radiography_Dataset"),
        os.path.join(WS, ".tmp", "hf", "orig", "COVID-19_Radiography_Dataset"),
    ]
)

KNOWN_CLASSES = ("Lung_Opacity", "Viral Pneumonia", "Normal")


def resolve_image(row_or_path) -> str:
    """把 manifest 里的 path 解析为当前机器可用的图像路径。

    优先使用原始 path；不存在时按 class 目录名在 CXR_RAW 下重新定位。
    """
    p = row_or_path["path"] if isinstance(row_or_path, dict) else str(row_or_path)
    p = str(p).replace("\\", "/")
    if os.path.exists(p):
        return p
    q = os.path.join(RAW, p)
    if os.path.exists(q):
        return q
    parts = p.split("/")
    for c in KNOWN_CLASSES:
        if c in parts:
            i = len(parts) - 1 - parts[::-1].index(c)
            q = os.path.join(RAW, *parts[i:])
            if os.path.exists(q):
                return q
    if isinstance(row_or_path, dict):
        cls, name = row_or_path.get("class"), row_or_path.get("name")
        if cls and name:
            for ext in ("", ".jpg", ".png"):
                q = os.path.join(RAW, cls, name + ext)
                if os.path.exists(q):
                    return q
    return p
