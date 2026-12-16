# -*- coding: utf-8 -*-
"""Build the mechanism addendum (v1.1): Grad-CAM localisation + deletion curves, dev only.

v1.1 note: the first build quoted numbers from an aborted run whose tensors had the
wrong dimensions. This build reads the corrected summary.json and states the negative
finding honestly.
"""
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
OUT = os.path.join(WS, "机制补充分析_Grad-CAM与删除曲线_v1.1.docx")

NAVY = RGBColor(0x1F, 0x38, 0x64); BLUE = RGBColor(0x2E, 0x74, 0xB5)
GREY = RGBColor(0x59, 0x59, 0x59); BODY = RGBColor(0x26, 0x26, 0x26)
RED = RGBColor(0xB0, 0x30, 0x2E)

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
p.paragraph_format.space_before = Pt(90)
r = p.add_run("机制补充分析"); r.font.size = Pt(28); r.font.bold = True; r.font.color.rgb = NAVY; _cn(r, "微软雅黑")
para("Grad-CAM 定位统计与删除曲线（dev-only，负结果）", size=12, color=BLUE, before=8, after=22,
     align=WD_ALIGN_PARAGRAPH.CENTER)
table(["项目", "内容"], [
    ["数据", "frozen_v2 dev 2,431 张；其中官方肺掩膜可评估 %d 张；不触碰 calib/test" % S["n_maskable"]],
    ["模型", "rep0 五折模型，每张图只用未训练过它的那个模型"],
    ["解释方法", "Grad-CAM（末尾 5×5 特征图）+ 8×8 网格删除曲线"],
    ["结论", "CAM 定位能力弱，删除曲线与随机无差异；不构成「模型看肺」的证据"],
], [3.2, 13.0], size=9)
para("")

# ---------------- 0 摘要 ----------------
h("0  摘要")
para("结论先行：本模型的 Grad-CAM 没有给出可用的肺野定位。CAM 能量落在官方肺掩膜内的比例为 %.3f，"
     "而掩膜本身只占图像面积的 25.5%%，即仅比随机高约 4 个百分点；指向游戏命中率 %.3f，与按面积随机的 0.255 基本持平；"
     "按 CAM 排序遮挡（删除曲线 %.4f）与随机顺序（%.4f）没有差别。"
     % (S["cam_energy_inside_lung_mean"], S["pointing_game_accuracy"],
        S["deletion_auc_cam_mean"], S["deletion_auc_random_mean"]), indent=0.74)
para("这与 S4 的结论方向一致：完整图与「只看肺外」都能达到较高分类性能，说明模型使用全局与肺外线索。"
     "Grad-CAM 在本模型上不构成「看肺」的正面证据，也不能反过来当成「没看肺」的证明——它只是在这套设置下失效。",
     indent=0.74)
para("更正说明：v1.0 曾报告肺内能量 0.946、指向命中 0.948、删除曲线 0.834，这些数字来自一次特征张量维度错误的中间运行，"
     "已作废；本版全部数字由修正后的脚本重跑得到。", color=RED, indent=0.74)

# ---------------- 1 方法 ----------------
h("1  方法")
para("Grad-CAM：对 DenseNet121 末尾特征图（1,024×5×5）计算预测类 logit 的梯度，按通道求空间平均得到权重，"
     "加权求和后 ReLU，再上采样到 160×160 并归一化。", indent=0.74)
para("定位指标：CAM 能量落在肺掩膜内的比例；指向游戏（CAM 最大值是否落在掩膜内），随机期望为掩膜面积 0.255。",
     indent=0.74)
para("删除曲线：160×160 划成 8×8 网格，按 CAM 均值从高到低逐格置零（10 步），每步记录预测类概率；"
     "随机顺序作对照。曲线均值越低，说明遮挡 CAM 高亮区域越能摧毁该预测。", indent=0.74)

# ---------------- 2 定位 ----------------
h("2  定位统计")
rows = []
for cls, v in S["per_class"].items():
    rows.append([cls, v["n"], "%.3f" % v["cam_energy_inside_lung"], "%.3f" % v["pointing_game"]])
table(["类别", "n", "CAM 能量在肺内", "指向命中率"], rows, [4.2, 2.6, 4.8, 4.4], size=9)
para("全库均值：肺内 %.3f、20px 边框环 %.3f（边框环面积占 43.8%%）。两类都接近面积比例，没有出现「集中」形态。"
     % (S["cam_energy_inside_lung_mean"], S["cam_energy_border_mean"]), indent=0.74)
para("补充诊断（120 张抽样）：CAM 峰值落在 5×5 网格的中央列（第 2–3 行第 3 列）占 86%，前 5 个格子只占 0.38 的能量；"
     "这解释了指向上不去——峰值落在纵隔/中央区，而掩膜只覆盖两侧肺野。", indent=0.74)

# ---------------- 3 删除 ----------------
h("3  删除曲线")
rows = []
for cls, v in S["per_class"].items():
    rows.append([cls, "%.4f" % v["deletion_auc_cam"], "%.4f" % v["deletion_auc_random"],
                 "%.4f" % (v["deletion_auc_random"] - v["deletion_auc_cam"])])
rows.append(["全体", "%.4f" % S["deletion_auc_cam_mean"], "%.4f" % S["deletion_auc_random_mean"],
             "%.4f" % (S["deletion_auc_random_mean"] - S["deletion_auc_cam_mean"])])
table(["类别", "删除 AUC（CAM）", "删除 AUC（随机）", "差值（随机−CAM）"], rows,
      [3.6, 4.6, 4.6, 5.0], size=9)
para("终点概率：CAM 顺序 %.3f，随机顺序 %.3f。"
     % (S["deletion_final_prob_cam"], S["deletion_final_prob_random"]), indent=0.74)
para("Lung_Opacity 的 CAM 顺序删除 AUC 反而高于随机（0.643 vs 0.556），说明这些高亮格子对预测并非关键；"
     "其余两类差异都在 0.02 以内。三类的共同结论是：CAM 排序没有优于随机。", indent=0.74)

# ---------------- 4 解读 ----------------
h("4  解读与限度")
para("可以写进结论的三句话：① 在本设置下 Grad-CAM 未能定位到肺野，CAM 排序的遮挡效果与随机无异，"
     "因此「热图在肺内」不能作为模型有效性证据；"
     "② 该负结果与 S4（仅肺外输入仍可达 0.83 AUC）方向一致，提示模型依赖全局纹理与肺外线索；"
     "③ 因此「模型是否看肺」在本项目中只能由输入消融实验回答，不能由 CAM 回答。", indent=0.74)
para("不能写的话：不能由 CAM 弥散推出「模型完全没用肺内信息」——CAM 是 5×5 分辨率的相关性解释，"
     "对弥散型决策天然不敏感；也不能反过来用 CAM 弥散去否定四臂实验中肺野臂 0.9808 的结果。", indent=0.74)
para("方法修正建议：若要继续做定位研究，应换更高分辨率的解释方法（如逐像素遮挡、Integrated Gradients）"
     "或在训练时加肺野监督，而不是继续调 Grad-CAM 的可视化参数。", indent=0.74)

doc.save(OUT)
print("saved", OUT, os.path.getsize(OUT))