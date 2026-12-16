# -*- coding: utf-8 -*-
"""Build a compact submission report (3 pages)."""
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from cxr_config import WS
OUT = os.path.join(WS, "胸部X线三分类_项目总结_提交版_v1.0.docx")

NAVY = RGBColor(0x1F, 0x38, 0x64); BLUE = RGBColor(0x2E, 0x74, 0xB5)
GREY = RGBColor(0x59, 0x59, 0x59); BODY = RGBColor(0x26, 0x26, 0x26)

doc = Document()
s = doc.sections[0]
s.page_width, s.page_height = Cm(21.0), Cm(29.7)
s.left_margin = s.right_margin = Cm(2.4)
s.top_margin = Cm(2.2); s.bottom_margin = Cm(2.0)


def _cn(r, f="等线"):
    r.font.name = f; r._element.rPr.rFonts.set(qn("w:eastAsia"), f)


def para(t="", size=10.5, color=BODY, before=0, after=5, indent=0.74,
         align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(before); pf.space_after = Pt(after); pf.line_spacing = 1.4
    if indent:
        pf.first_line_indent = Cm(indent)
    p.alignment = align
    r = p.add_run(t); r.font.size = Pt(size); r.font.bold = bold
    r.font.color.rgb = color; _cn(r)


def h1(t):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(12); pf.space_after = Pt(4); pf.keep_with_next = True
    r = p.add_run(t); r.font.size = Pt(13.5); r.font.bold = True
    r.font.color.rgb = NAVY; _cn(r, "微软雅黑")


def bullet(t, size=10):
    p = doc.add_paragraph(style="List Bullet"); pf = p.paragraph_format
    pf.space_before = Pt(0); pf.space_after = Pt(2); pf.line_spacing = 1.3
    pf.left_indent = Cm(0.85); pf.first_line_indent = Cm(-0.4)
    r = p.add_run(t); r.font.size = Pt(size); r.font.color.rgb = BODY; _cn(r)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), fill); tcPr.append(sh)


def table(headers, rows, widths, size=8.5):
    tot = sum(widths)
    if tot > 16.2:
        widths = [round(w * 16.2 / tot, 2) for w in widths]
    t = doc.add_table(rows=1, cols=len(headers)); t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    for j, hd in enumerate(headers):
        c = t.rows[0].cells[j]; c.width = Cm(widths[j]); shade(c, "1F3864")
        p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(hd); r.font.size = Pt(size); r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF); _cn(r)
    for i, row in enumerate(rows):
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].width = Cm(widths[j])
            if i % 2 == 1:
                shade(cells[j], "F4F6FA")
            p = cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(v)); r.font.size = Pt(size); r.font.color.rgb = BODY; _cn(r)


# cover
para("胸部 X 线三分类项目", size=11, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, before=30, after=4)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("项目总结（提交版）"); r.font.size = Pt(24); r.font.bold = True; r.font.color.rgb = NAVY
_cn(r, "微软雅黑")
para("正常 / 肺部阴影 / 病毒性肺炎 · 数据：Lung X-Ray Image 3,475 张 · 2026 年 12 月",
     size=9, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, after=14)

h1("一、做了什么")
bullet("数据处理：3,475 张 → 去重与近重复隔离后 3,473 张；dev/calib/test = 2,431/522/520；跨集合泄漏检查 0 违规；官方肺掩膜匹配 1,898 张（dev）。")
bullet("正式基线：DenseNet121，5 折×3 重复×10 轮，共 15 个模型；保存 OOF、配置哈希与全部权重。")
bullet("可靠性：温度缩放（T=0.854）+ Mondrian 保形（α=0.10，按类校准）；test 一次性评估，之后不再改任何设置。")
bullet("机制核查：四臂输入消融、推理期消融、遮挡训练、Grad-CAM 与删除曲线。")
bullet("补测：corruption 稳健性、20 轮收敛、低 margin 敏感性、3 模型集成。")

h1("二、关键结果（dev 与 test）")
table(["项目", "结果"], [
    ["基线 dev OOF macro-AUC", "0.9845（三次重复 0.9836–0.9855）；折均值 0.9846 ± 0.0046"],
    ["基线 dev OOF macro-F1", "0.9398；分类别召回 0.917 / 0.906 / 0.990"],
    ["test 单次评估", "macro-AUC 0.9851（95% CI 0.9771–0.9919）；acc 0.9154；F1 0.9173"],
    ["校准", "calib 样本外 ECE 0.0290 → 0.0230；test ECE 0.0368"],
    ["保形", "test 覆盖率 0.9058（名义 0.90）；平均集合 1.22 类；空集 6.9%"],
    ["输入消融", "完整图 0.9845 / 仅肺野 0.9808 / 仅边缘 0.9493 / 仅掩膜几何 0.9523"],
    ["遮挡与推理消融", "推理期去边缘 −0.1446；遮挡训练后「仅肺外」仍 0.9161（+0.0859）"],
    ["稳健性", "高斯 σ=0.05：acc 0.619、AUC 0.905；平均相对错误上升 12.64"],
    ["集成", "3 模型集成 0.9876，配对 ΔAUC +0.0031（CI −0.0023~+0.0086，不显著）"],
], [4.4, 11.8], size=8.5)

h1("三、结论与边界")
para("结论 1：这批数据内部，三分类可稳定区分（test 0.985），校准与保形有经验覆盖，全部结果可复现。", indent=0.0)
para("结论 2：模型使用了肺外纹理与全局结构（仅肺外 0.949、去边缘掉 0.144），"
     "Grad-CAM 在本模型上定位失效（肺内能量 0.298，删除曲线与随机无异）。因此 0.98 不能读成「学会看肺炎」。", indent=0.0)
para("结论 3：结论只适用于内部同分布；数据无患者 ID、类别与来源高度绑定，不构成临床泛化声明。"
     "对外汇报请同时给出结论 1 与结论 2。", indent=0.0)

h1("四、主要文件")
table(["文件", "内容"], [
    ["胸部X线三分类项目_进阶技术方案_v3.4.docx", "四周主线方案 + 实际执行偏差"],
    ["P6正式基线_结果与四项修正_v1.0.docx", "基线结果与统计口径"],
    ["校准、保形与遮挡机制实验_执行记录_v1.0.docx", "S1–S4 与稳健性"],
    ["输入消融与CAM对照表_v1.0.docx", "消融 vs CAM 对照"],
    ["P9集成正式评估_v1.0.docx", "集成评估"],
    ["cxr-tri\\experiments\\", "OOF、权重、配置与 logits 哈希"],
], [8.6, 7.6], size=8.5)

para("复现入口：cxr-tri\\prep.py → formal_baseline.py → arms_same.py → calib_conformal.py → test_eval.py",
     size=8.5, color=GREY, before=8)

doc.save(OUT)
print("saved", OUT, os.path.getsize(OUT))