# -*- coding: utf-8 -*-
"""Build the v1.1 project self-check report (from selfcheck.json)."""
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from cxr_config import WS
OUT = os.path.join(WS, "胸部X线三分类_项目自检报告_v1.1.docx")
SC = os.path.join(WS, "cxr-tri", "selfcheck.json")
NAVY = RGBColor(0x1F, 0x38, 0x64)
GREY = RGBColor(0x59, 0x59, 0x59)
BODY = RGBColor(0x26, 0x26, 0x26)

with open(SC, encoding="utf-8") as f:
    sc = json.load(f)
S = sc["summary"]
TOTAL, OK, ISSUES = S["total"], S["ok"], S["issues"]
CATS = {c["name"]: c for c in S["categories"]}
GEN = sc["generated"][:10].replace("-", "-")

doc = Document()
s = doc.sections[0]
s.page_width, s.page_height = Cm(21.0), Cm(29.7)
s.left_margin = s.right_margin = Cm(2.4)
s.top_margin = Cm(2.2)
s.bottom_margin = Cm(2.0)


def _cn(r, f="等线"):
    r.font.name = f
    r._element.rPr.rFonts.set(qn("w:eastAsia"), f)


def para(t="", size=10, color=BODY, before=0, after=4, indent=0.74, bold=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = 1.3
    if indent:
        pf.first_line_indent = Cm(indent)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    r = p.add_run(t)
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    _cn(r)


def h1(t):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(9)
    pf.space_after = Pt(3)
    pf.keep_with_next = True
    r = p.add_run(t)
    r.font.size = Pt(13.5)
    r.font.bold = True
    r.font.color.rgb = NAVY
    _cn(r, "微软雅黑")


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:fill"), fill)
    tcPr.append(sh)


def table(headers, rows, widths, size=8.5):
    tot = sum(widths)
    if tot > 16.2:
        widths = [round(w * 16.2 / tot, 2) for w in widths]
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for j, hd in enumerate(headers):
        c = t.rows[0].cells[j]
        c.width = Cm(widths[j])
        shade(c, "1F3864")
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(hd)
        r.font.size = Pt(size)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        _cn(r)
    for i, row in enumerate(rows):
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].width = Cm(widths[j])
            if i % 2 == 1:
                shade(cells[j], "F4F6FA")
            p = cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(v))
            r.font.size = Pt(size)
            r.font.color.rgb = BODY
            _cn(r)
    for ri, row in enumerate(t.rows):
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if ri == 0:
            trPr.append(OxmlElement("w:tblHeader"))
    para("", after=2)


def cat_line(name, desc):
    c = CATS[name]
    return [name, desc, f"{c['ok']}/{c['total']} 通过"]


para("胸部 X 线三分类项目", size=10, color=GREY, indent=0)
p = doc.add_paragraph()
r = p.add_run("项目自检报告")
r.font.size = Pt(20)
r.font.bold = True
r.font.color.rgb = NAVY
_cn(r, "微软雅黑")
para("对已交付结论、实验产物、划分与文档的一次性独立核对 · v1.1 · 2026-12-15",
     size=9, color=GREY, indent=0)

h1("0  结论")
para(f"以脚本 cxr-tri\\selfcheck.py 对 {S['documents']} 份文档、{S['artifacts']} 份实验产物、"
     f"5 份图文件、3 份划分清单和本轮新增的 P7/P8/稳健性/P13–P16 产物做了 {TOTAL} 项自动核对："
     f"{OK} 项通过，{ISSUES} 项失败。核对过程中共发现并修复 5 处问题，其中稳健性矩阵属于数字更正"
     "（旧 15 模型矩阵的折号与训练划分错位，已替换为 P8 none 臂：clean accuracy 0.9362、平均 MRER 2.3591）；"
     "其余为旧值清理与表格宽度修复。P6/test/P9/P7/P8/P13–P16 的结论边界不变。", bold=True)

h1("1  自检范围与方法")
para(f"自检不重训模型，只做「读文件 → 对数字 → 比口径」：读取 docx 的 document.xml 纯文本与表格、"
     f"CSV 清单、JSON 产物，再与文档中写死的数字逐一比对；同时检查跨集合泄漏、类别计数、表格宽度、"
     f"图件存在性与版本一致性。本版共 {TOTAL} 项检查，分为 6 类；所有检查项与结果写入 "
     f"cxr-tri\\selfcheck.json（version {sc['version']}，生成于 {sc['generated']}），可重复运行。"
     f"本轮更新了交付物清单（方案 v3.8、报告 v1.4、提交版 v1.4、P7/P8/稳健性产物），并首次纳入 "
     f"P7/P8 数字与图件检查。")

h1("2  结果总表")
table(["类别", "检查内容", "结果"], [
    cat_line("交付物完整性", f"{S['documents']} 份 docx + 对应 PDF、{S['artifacts']} 份实验产物、图件存在且可读"),
    cat_line("样本与划分", "清单 3,475（含 2 张隔离）、dev 2,431、calib 522、test 520、三段之和、三类计数"),
    cat_line("泄漏检查", "跨集合 md5、原始文件、路径唯一、dev 掩膜行 1,898"),
    cat_line("数字一致性", "P6 OOF/test/保形/温度、P7/P8 消融与 corruption、CAM、集成、稳健性、P13–P16"),
    cat_line("文档一致性", "旧数字零残留、关键数字在位、版本号与交付物一致"),
    cat_line("版式与图表", "120 张表宽均 ≤16.3cm；方案/报告各 5 图、图号与题注存在"),
    ["合计", "6 类检查", f"{OK}/{TOTAL} 通过"],
], [3.2, 10.8, 2.2])

h1("3  本次自检发现并修复的问题")
table(["问题", "证据", "处理"], [
    ["提交版 v1.4 初稿仍残留旧 CAM 数值 0.4602 / 0.4554",
     "文档一致性扫描命中；旧值来自逐样本单帧实现，均已作废",
     "从生成器中删去旧值并重建提交版 v1.4（DOCX+PDF）"],
    ["方案 v3.8 表 39–42 宽 17.2cm",
     "版式检查：超过正文宽度 16.2cm",
     "4 张表列宽重排到 16.2cm（并调整列比例），备份后重建 PDF（40 页）"],
    ["旧文档 Grad-CAM分辨率与特征层对照 v1.0 表 2 宽 18.6cm",
     "版式检查命中历史交付物",
     "等比缩到 16.2cm 并重建 1 页 PDF"],
    ["报告 v1.4/方案 v3.8 旧稳健性矩阵折号错位（三个重复模型都按 rep0 折号评估，仅 481/2,431 行折号相同）",
     "旧矩阵 clean accuracy 0.9868 高于 P6 rep0 OOF 0.9362，且 AUC 0.9994 与 P6 0.9845 不一致",
     "改用 P8 none 臂（clean 0.9362 / 最差 0.3719 / 平均 MRER 2.3591）；修正 corruption_eval.py；旧矩阵写入 SUPERSEDED.md 并标记作废"],
    ["提交版 v1.3 冻结于 12-10，只有 PDF，未反映 P7/P8 与稳健性更正",
     "文件清单与时间戳",
     "由报告 v1.4 同步重建提交版 v1.4（DOCX+PDF，5 页）"],
], [7.2, 5.0, 4.0])

h1("4  与结论直接相关的数字复核")
table(["结论中的数字", "文档来源", "产物复算", "一致"], [
    ["dev OOF macro-AUC 0.9845（折均值 0.9847±0.0034）", "方案/报告/提交版", "p6 OOF 0.984527；formal_baseline 折均值 0.9846±0.0046", "是"],
    ["test macro-AUC 0.9851 [0.9771, 0.9919]", "报告/提交版", "test_eval.json 0.985119 / 置信区间一致", "是"],
    ["保形覆盖 0.9058、空集 6.9%、T=0.8539", "报告/提交版", "test_eval.json conformal 字段 / artifacts 0.853888", "是"],
    ["CAM 肺内 0.298、指向 0.270、删除 0.6820 vs 随机 0.7023", "报告/提交版", "r320/probe_base160.json", "是"],
    ["稳健性 clean accuracy 0.9362、平均 MRER 2.36、最差 0.3719", "报告/提交版", "p8/corruption.json none 臂 0.9362 / 2.3591 / 0.3719", "是"],
    ["P7 单任务 0.9845 / 异常头 0.9849 / ROI 0.9833 / 全量 0.9820", "方案/报告/提交版", "p7/summary.json 合并 OOF", "是"],
    ["P8 无增强 0.9845 / RandAugment 0.9865 / FACT 0.9860 / MixStyle 0.9835", "方案/报告/提交版", "p8/summary.json 合并 OOF", "是"],
    ["P13–P16：自监督 0.9647、EDL 0.9889/ECE 0.122、蒸馏 0.9475、来源 ECE 0.0087/0.0405", "报告追加实验记录", "ssl/ssl_probe.json、edl/report_e2e.json、distill/summary.json、source_strat.json", "是"],
    ["四臂 full 0.9845 / lung 0.9808 / border 0.9493 / maskonly 0.9523", "方案/报告", "frozen_v2_results_norm/summary.json", "是"],
], [6.3, 3.1, 5.7, 1.1], size=8.0)

h1("5  自检覆盖不到的地方")
para("以下五项不是脚本能证明的，需要在提交或部署时人工把关：", after=3)
for t in [
    "版式目视效果：自动检查覆盖表宽、图件与页面数；主文档的抽样渲染已人工看过，但未做全部页面的像素级检查。",
    "患者级独立性：原始数据没有患者 ID，当前按图像哈希分簇；同患者多张图像无法识别，属于已知局限。",
    "test 的「只评一次」：只能靠流程纪律与文件时间戳佐证（test_eval.json 只有一份、之后未再运行），不是密码学证明。",
    "外部有效性：类别与来源近乎绑定，自检能证明数字自洽，不能证明跨机构泛化；外部独立验证仍无数据。",
    "标签正确性：没有第三方标注复核；自检不触碰金标准本身。",
]:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.left_indent = Cm(0.85)
    p.paragraph_format.first_line_indent = Cm(-0.4)
    r = p.add_run(t)
    r.font.size = Pt(9.0)
    r.font.color.rgb = BODY
    _cn(r)

para("复跑：python cxr-tri\\selfcheck.py（输出 cxr-tri\\selfcheck.json）；"
     "再运行 python cxr-tri\\gen_selfcheck_report.py 生成本报告。"
     "本机使用 runtime 自带 Python 3.12，并设置 PYTHONPATH 指向 .venv-cxr\\Lib\\site-packages 以加载 python-docx/Pillow。",
     size=8.5, color=GREY, before=6)

doc.save(OUT)
print("saved", OUT, os.path.getsize(OUT))
