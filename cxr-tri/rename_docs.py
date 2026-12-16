# -*- coding: utf-8 -*-
"""结题报告 v1.3 与 追加实验记录 v1.1：去周口径与方案名（子串替换）。"""
from docx import Document
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

from cxr_config import WS


def set_text(p, s):
    pPr = p._p.pPr
    rPr = None
    for r in p._p.findall(qn('w:r')):
        if rPr is None and r.find(qn('w:rPr')) is not None:
            rPr = r.find(qn('w:rPr'))
    for child in list(p._p):
        if child is pPr:
            continue
        p._p.remove(child)
    run = OxmlElement('w:r')
    if rPr is not None:
        run.append(rPr.__deepcopy__(True))
    t = OxmlElement('w:t')
    t.set(qn('xml:space'), 'preserve')
    t.text = s
    run.append(t)
    p._p.append(run)


def apply(path, out, pairs):
    d = Document(path)
    for p in d.paragraphs:
        t = p.text
        if not t:
            continue
        nt = t
        for old, new in pairs:
            nt = nt.replace(old, new, 1)
        if nt != t:
            set_text(p, nt)
    d.save(out)
    print("saved", out)


apply(
    WS + r"\胸部X线三分类项目_结题报告_v1.2.docx",
    WS + r"\胸部X线三分类项目_结题报告_v1.3.docx",
    [
        ("机制实验 · 限度 · v1.2", "机制实验 · 追加实验 · 限度 · v1.3"),
        ("九、第 5–6 周追加实验（六周计划收尾）", "九、追加实验（P13–P16）"),
        ("第 5–6 周：ssl_contrast.py", "追加实验：ssl_contrast.py"),
        ("W5–6 执行记录：四周方案第5-6周执行记录_v1.0.docx / .pdf",
         "追加实验记录：追加实验记录_v1.0.docx / .pdf"),
    ],
)

apply(
    WS + r"\四周方案第5-6周执行记录_v1.0.docx",
    WS + r"\追加实验记录_v1.0.docx",
    [
        ("胸部 X 线三分类 · 第 5–6 周执行记录", "胸部 X 线三分类 · 追加实验记录"),
        ("来源分层    v1.0", "来源分层    v1.1"),
        ("按 v3.4 六周方案，W1–W4 的主线（P0–P12）已全部执行并出报告；W5–W6 追加四项：",
         "在主线（P0–P12）已全部执行并出报告的基础上，另行追加四项："),
        ("W5–W6 四项全部完成", "追加四项全部完成"),
        ("本记录：四周方案第5-6周执行记录_v1.0.docx / .pdf", "本记录：追加实验记录_v1.0.docx / .pdf"),
    ],
)
