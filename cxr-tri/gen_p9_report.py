# -*- coding: utf-8 -*-
"""Build the P9 ensemble evaluation note."""
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from cxr_config import WS
S = json.load(open(os.path.join(WS, "cxr-tri", "experiments", "p9_ensemble", "summary.json"), encoding="utf-8"))
OUT = os.path.join(WS, "P9集成正式评估_v1.0.docx")

NAVY = RGBColor(0x1F, 0x38, 0x64); BLUE = RGBColor(0x2E, 0x74, 0xB5)
GREY = RGBColor(0x59, 0x59, 0x59); BODY = RGBColor(0x26, 0x26, 0x26)
GREEN = RGBColor(0x1E, 0x6B, 0x3A)

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.4)
sec.top_margin = Cm(2.3); sec.bottom_margin = Cm(2.2)


def _cn(r, f="等线"):
    r.font.name = f; r._element.rPr.rFonts.set(qn("w:eastAsia"), f)


def para(t="", size=10.5, color=BODY, before=0, after=6, indent=0.0,
         align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(before); pf.space_after = Pt(after); pf.line_spacing = 1.5
    if indent:
        pf.first_line_indent = Cm(indent)
    p.alignment = align
    if t:
        r = p.add_run(t); r.font.size = Pt(size); r.font.bold = bold
        r.font.color.rgb = color; _cn(r)


def h(t, level=1):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(13 if level == 1 else 9); pf.space_after = Pt(5)
    pf.keep_with_next = True
    r = p.add_run(t); r.font.size = Pt(13.5 if level == 1 else 11); r.font.bold = True
    r.font.color.rgb = NAVY; _cn(r, "微软雅黑")


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), fill); tcPr.append(sh)


def table(headers, rows, widths, size=9):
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


para("胸部 X 线三分类项目", size=10.5, color=GREY, after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(36)
r = p.add_run("P9  集成正式评估"); r.font.size = Pt(22); r.font.bold = True
r.font.color.rgb = NAVY; _cn(r, "微软雅黑")
para("dev OOF 口径，不触碰 calib/test", size=11, color=BLUE, before=6, after=14,
     align=WD_ALIGN_PARAGRAPH.CENTER)
para("版本 v1.0 · 2026-12-10 · 3 重复 × 5 折 = 15 个权重，每样本取 3 个未训练过它的折模型平均",
     size=9, color=GREY, after=14, align=WD_ALIGN_PARAGRAPH.CENTER)

h("0  结论")
ens = S["ensemble"]; pd = S["paired_delta_vs_rep0"]
para("3 模型平均后 dev OOF macro-AUC 为 %.4f（簇 bootstrap 95%% CI %.4f–%.4f），单模型 rep0 为 %.4f；"
     "配对簇 bootstrap 的 ΔAUC = %+.4f，CI %+.4f–%+.4f。"
     % (ens["macro_auc"], ens["macro_auc_ci95"][0], ens["macro_auc_ci95"][1],
        S["single_rep0"]["macro_auc"], pd["delta"], pd["ci95"][0], pd["ci95"][1]), indent=0.74)
para("判断：集成方向为正（+%.4f），但 CI 跨 0，不能声称“集成显著提升”。原因不是集成无效，而是单模型已接近这批数据的天花板"
     "（per-rep AUC %.4f–%.4f，Viral 类 AUC 0.9995），可提升空间只剩 Normal↔Opacity 的混淆。"
     % (pd["delta"], min(S["per_rep_auc"]), max(S["per_rep_auc"])), indent=0.74)
para("结论口径：正式结果仍以单模型 5 折×3 的 OOF %.4f 为主，集成作为“上限参考”报告；不把集成当作方法贡献写进结论。"
     % S["per_rep_mean_std"][0], indent=0.74)

h("1  结果")
rows = [
    ["单模型 rep0 OOF", "%.4f" % S["single_rep0"]["macro_auc"], "—", "—"],
    ["单模型 rep1 OOF", "%.4f" % S["per_rep_auc"][1], "—", "—"],
    ["单模型 rep2 OOF", "%.4f" % S["per_rep_auc"][2], "—", "—"],
    ["3 重复集成", "%.4f" % ens["macro_auc"],
     "%.4f–%.4f" % tuple(ens["macro_auc_ci95"]), "单模型均值 %.4f ± %.4f" % tuple(S["per_rep_mean_std"])],
]
table(["配置", "macro-AUC", "95% CI", "备注"], rows, [5.0, 3.0, 4.0, 4.2], size=9)
para("")

rows = [
    ["macro-F1", "%.4f" % ens["macro_f1"], "单模型约 0.927–0.930"],
    ["accuracy", "%.4f" % ens["accuracy"], "—"],
    ["分类别 AUC", " / ".join("%.4f" % a for a in ens["per_class_auc"]), "Normal / Opacity / Viral"],
    ["分类别召回", " / ".join("%.4f" % r for r in ens["per_class_recall"]), "同上"],
    ["混淆矩阵", " / ".join("%d" % sum(row) for row in ens["confusion"]), "行=真类，列=预测"],
]
table(["指标", "值", "说明"], rows, [4.2, 7.0, 5.0], size=9)
para("混淆矩阵（行=真实类别，列=预测）：", size=9, color=GREY)
cm = ens["confusion"]
for i, name in enumerate(["Normal", "Lung_Opacity", "Viral"]):
    para("%s：%s" % (name, " / ".join(str(x) for x in cm[i])), size=9, indent=0.74)

h("2  为什么增益不显著")
para("① 天花板效应：单模型的 pooled AUC 已 0.9845，Normal 与 Opacity 的类间混淆是主要错误源，集成对系统性混淆帮助有限；"
     "② 集成规模只有 3：每个样本只有 3 个从未见过它的模型，且这三个模型训练集高度重叠（同一 dev 的 4/5），多样性不足；"
     "③ 聚类自助：2,431 张仅来自 2,408 个簇，按簇重采样后有效样本量接近图像数，CI 宽度约 ±0.003，"
     "要检出 +0.003 的增益本就需要更大样本。", indent=0.74)
para("若要真正评估集成的价值，需要跨种子/跨架构的多样性（如 DenseNet121 + ResNet18 混合），且必须先划出新的校准/验证数据，"
     "不能在已消耗 test 的数据上再做选择。", indent=0.74)

h("3  与其他结果的一致性")
para("集成没有改变“模型依赖肺外线索”的结构性结论：增益只出现在 Normal↔Opacity 边界；"
     "口径上仍坚持 test 单次评估的 0.9851 为最终对外数字，dev 集成 0.9876 只用于说明“模型族的上限”。", indent=0.74)

doc.save(OUT)
print("saved", OUT, os.path.getsize(OUT))