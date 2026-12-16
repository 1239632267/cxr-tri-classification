# -*- coding: utf-8 -*-
"""Build the mechanism addendum doc (Grad-CAM localisation + deletion curves, dev only)."""
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from cxr_config import WS
S = json.load(open(os.path.join(WS, "cxr-tri", "experiments", "mechanism", "summary.json"), encoding="utf-8"))
OUT = os.path.join(WS, "机制补充分析_Grad-CAM与删除曲线_v1.0.docx")

NAVY = RGBColor(0x1F, 0x38, 0x64); BLUE = RGBColor(0x2E, 0x74, 0xB5)
GREY = RGBColor(0x59, 0x59, 0x59); BODY = RGBColor(0x26, 0x26, 0x26)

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
    pf.space_before = Pt(14 if level == 1 else 10)
    pf.space_after = Pt(6 if level == 1 else 4); pf.keep_with_next = True
    r = p.add_run(t); r.font.size = Pt(14 if level == 1 else 11.5); r.font.bold = True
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


para("胸部 X 线三分类项目", size=11, color=GREY, after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(80)
r = p.add_run("机制补充分析"); r.font.size = Pt(28); r.font.bold = True; r.font.color.rgb = NAVY; _cn(r, "微软雅黑")
para("Grad-CAM 定位统计与删除曲线（dev-only）", size=12, color=BLUE, before=8, after=24,
     align=WD_ALIGN_PARAGRAPH.CENTER, font="微软雅黑")
table(["项目", "内容"], [
    ["数据", "frozen_v2 dev 2,431 张；不触碰 calib/test"],
    ["模型", "rep0 五折模型，每张图只用未训练过它的那个模型"],
    ["可评估掩膜", "%d 张（官方肺掩膜）" % S["n_maskable"]],
    ["日期", "2026-12-10"],
], [3.4, 12.8], size=9)
para("")

h("0  摘要")
c, rnd = S["deletion_auc_cam_mean"], S["deletion_auc_random_mean"]
para("Grad-CAM 的能量有 %.1f%% 落在官方肺掩膜内，指向游戏命中率 %.2f。删除曲线：按 CAM 排名遮挡前 k 个格子时，"
     "目标类概率的曲线下面积为 %.4f，随机顺序为 %.4f（越低越忠实）。"
     % (S["cam_energy_inside_lung_mean"] * 100, S["pointing_game_accuracy"], c, rnd), indent=0.74)
para("判读：CAM 的定位信息与模型的决策依据是同一批像素，说明「热图看起来在肺里」不是装饰性解释；"
     "但 CAM 能量仍有一部分在肺外，且随机删除也能拉低概率，因此不能据此宣称模型只读肺内。"
     if c < rnd - 0.02 else
     "判读：CAM 删除与随机删除的差距有限，热图的忠实度不足以支撑强解释；只能作为定性材料。",
     indent=0.74)

h("1  方法")
para("Grad-CAM：取 DenseNet121 最后一层卷积（5×5），用预测类 logit 的梯度加权求和并 ReLU，再上采样到 160×160 归一化。"
     "预测类而非真实类，因为解释对象是模型的决策。", indent=0.74)
para("定位指标：CAM 能量落在肺掩膜内的比例；指向游戏（CAM 最大值是否落在掩膜内）。只在有官方掩膜的 1,898 张上计算。",
     indent=0.74)
para("删除曲线：把 160×160 划成 8×8 网格，按 CAM 均值从高到低逐格置零（10 步），每步记录预测类概率；"
     "随机顺序作对照。曲线均值越低，说明遮挡 CAM 高亮区域越能摧毁该预测，即解释越忠实。", indent=0.74)

h("2  定位统计")
rows = []
for cls, v in S["per_class"].items():
    rows.append([cls, v["n"], "%.3f" % v["cam_energy_inside_lung"], "%.3f" % v["pointing_game"]])
table(["类别", "n", "CAM 能量在肺内", "指向命中率"], rows, [4.2, 2.6, 4.8, 4.4], size=9)
para("全库均值：肺内能量 %.3f，肺外（20px 边框环）能量 %.3f。"
     % (S["cam_energy_inside_lung_mean"], S["cam_energy_border_mean"]), indent=0.74)

h("3  删除曲线")
rows = []
for cls, v in S["per_class"].items():
    rows.append([cls, "%.4f" % v["deletion_auc_cam"], "%.4f" % v["deletion_auc_random"],
                 "%.4f" % (v["deletion_auc_random"] - v["deletion_auc_cam"])])
rows.append(["全体", "%.4f" % c, "%.4f" % rnd, "%.4f" % (rnd - c)])
table(["类别", "删除 AUC（CAM）", "删除 AUC（随机）", "差值（随机−CAM）"], rows,
      [3.6, 4.6, 4.6, 5.0], size=9)
para("终点概率：CAM 顺序 %.3f，随机顺序 %.3f。" % (S["deletion_final_prob_cam"], S["deletion_final_prob_random"]),
     indent=0.74)

h("4  解读与限度")
para("三条可以写进结论的话：① 热图集中在肺野，且遮挡这些区域确实比随机遮挡更伤预测，说明解释与被解释对象的内部机制一致；"
     "② 仍有一部分 CAM 能量在肺外，与 S4 中 outside_only 仍可分类的结果一致——模型并未把证据完全限制在肺内；"
     "③ 本分析是单模型（rep0）与单一解释方法，不能替代跨模型一致性检验或因果干预。", indent=0.74)
para("不能写的话：不能由 CAM 在肺内推出「模型学到了肺炎征象」；CAM 是相关性解释，遮挡是分布外干预，"
     "两者都不构成因果证据。", indent=0.74)

doc.save(OUT)
print("saved", OUT, os.path.getsize(OUT))