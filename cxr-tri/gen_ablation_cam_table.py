# -*- coding: utf-8 -*-
"""Build the input-ablation vs CAM comparison table (formal, one evidence source)."""
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from cxr_config import WS
CAM = json.load(open(os.path.join(WS, "cxr-tri", "experiments", "mechanism", "summary.json"), encoding="utf-8"))
OCL = json.load(open(os.path.join(WS, "cxr-tri", "experiments", "occl", "summary.json"), encoding="utf-8"))
INF = json.load(open(os.path.join(WS, "cxr-tri", "experiments", "frozen_v2_results_norm", "occlusion.json"), encoding="utf-8"))
ARMS = {}
for a in ("full", "border", "lung", "maskonly"):
    ARMS[a] = json.load(open(os.path.join(WS, "cxr-tri", "experiments", "frozen_v2_results_norm", "arm_%s.json" % a), encoding="utf-8"))["macro_auc_mean"]
OUT = os.path.join(WS, "输入消融与CAM对照表_v1.0.docx")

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
    else:
        p.paragraph_format.line_spacing = Pt(10)


def h(t, level=1):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(12 if level == 1 else 9)
    pf.space_after = Pt(5); pf.keep_with_next = True
    r = p.add_run(t); r.font.size = Pt(13.5 if level == 1 else 11); r.font.bold = True
    r.font.color.rgb = NAVY; _cn(r, "微软雅黑")


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), fill); tcPr.append(sh)


def table(headers, rows, widths, size=9, align_center_from=1):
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
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j >= align_center_from else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(v)); r.font.size = Pt(size); r.font.color.rgb = BODY; _cn(r)


para("胸部 X 线三分类项目", size=10.5, color=GREY, after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
p = doc.add_paragraph(); p.paragraph_format.space_before = Pt(40)
r = p.add_run("输入消融与 Grad-CAM 的对照表"); r.font.size = Pt(22); r.font.bold = True
r.font.color.rgb = NAVY; _cn(r, "微软雅黑")
para("「模型看哪里」只保留一个证据来源：输入消融；CAM 作为失效对照", size=11, color=BLUE,
     before=6, after=14, align=WD_ALIGN_PARAGRAPH.CENTER)
para("版本 v1.0 · 2026-12-10 · dev 集（1,898 张掩膜子集 / 2,431 张全量，见每行标注）",
     size=9, color=GREY, after=16, align=WD_ALIGN_PARAGRAPH.CENTER)

# ---------------- 0 结论 ----------------
h("0  结论先行")
para("表 A 的输入消融给出的结论是：完整图 %.4f；去掉肺野纹理、只留肺外区域仍有 %.4f；反向只留肺野为 %.4f。"
     "表 B 的 CAM 三项指标都贴着随机水平（肺内能量 %.3f、指向 %.3f、删除曲线 %.4f vs %.4f）。"
     % (ARMS["full"], ARMS["border"], ARMS["lung"],
        CAM["cam_energy_inside_lung_mean"], CAM["pointing_game_accuracy"],
        CAM["deletion_auc_cam_mean"], CAM["deletion_auc_random_mean"]), indent=0.74)
para("因此本项目只采用一个口径回答「模型看什么」：以输入消融为准，CAM 在本模型上不提供额外信息。", indent=0.74)

# ---------------- 1 表 A ----------------
h("1  表 A  输入消融（性能口径：macro-AUC，OvR）")
rows = [
    ["四臂·完整图", "原图 160×160", "%.4f" % ARMS["full"], "—", "1,898"],
    ["四臂·仅肺野", "官方掩膜外置零", "%.4f" % ARMS["lung"], "%.4f" % (ARMS["lung"] - ARMS["full"]), "1,898"],
    ["四臂·仅边缘", "中心置零，只留 20px 环", "%.4f" % ARMS["border"], "%.4f" % (ARMS["border"] - ARMS["full"]), "1,898"],
    ["四臂·仅掩膜几何", "二值掩膜代替像素", "%.4f" % ARMS["maskonly"], "%.4f" % (ARMS["maskonly"] - ARMS["full"]), "1,898"],
    ["推理期消融·原图", "已训练 full 权重", "%.4f" % INF["original"]["macro_auc"], "—", "1,898"],
    ["推理期消融·去边缘", "推理时外圈置零", "%.4f" % INF["edge_zeroed"]["macro_auc"],
     "%.4f" % (INF["edge_zeroed"]["macro_auc"] - INF["original"]["macro_auc"]), "1,898"],
    ["推理期消融·肺野限定", "推理时掩膜内置零", "%.4f" % INF["lung_limited"]["macro_auc"],
     "%.4f" % (INF["lung_limited"]["macro_auc"] - INF["original"]["macro_auc"]), "1,898"],
    ["S4 对照·原图", "对照臂（不遮挡）", "%.4f" % OCL["control"]["macro_auc"], "—", "1,898"],
    ["S4 对照·仅肺外", "对照臂，掩膜内置零", "%.4f" % OCL["control"]["eval_variants"]["outside_only"]["macro_auc"],
     "%.4f" % (OCL["control"]["eval_variants"]["outside_only"]["macro_auc"] - OCL["control"]["macro_auc"]), "1,898"],
    ["S4 遮挡训练·原图", "训练时随机遮挡肺外", "%.4f" % OCL["occl"]["macro_auc"],
     "%.4f" % (OCL["occl"]["macro_auc"] - OCL["control"]["macro_auc"]), "1,898"],
    ["S4 遮挡训练·仅肺外", "同上，评估时掩膜内置零", "%.4f" % OCL["occl"]["eval_variants"]["outside_only"]["macro_auc"],
     "%.4f" % (OCL["occl"]["eval_variants"]["outside_only"]["macro_auc"] - OCL["control"]["eval_variants"]["outside_only"]["macro_auc"]), "1,898"],
    ["S4 遮挡训练·肺野限定", "同上，评估时掩膜外置零", "%.4f" % OCL["occl"]["eval_variants"]["lung_limited"]["macro_auc"],
     "%.4f" % (OCL["occl"]["eval_variants"]["lung_limited"]["macro_auc"] - OCL["control"]["eval_variants"]["lung_limited"]["macro_auc"]), "1,898"],
]
table(["实验", "输入处理", "macro-AUC", "ΔAUC", "n"], rows, [4.4, 5.2, 2.4, 2.4, 1.6], size=8.5)
para("注：Δ 行内以同组基线为参照——四臂以完整图为基线，推理期以原图为基线，S4 行为 occl 减 control。"
     "«仅边缘»«仅掩膜几何» 高于机会水平（0.5）但显著低于完整图，说明肺外与掩膜形状都携带类信息。"
     "«肺野限定» 的大幅下降混有分布外输入效应，不能单独读成「模型靠肺野」。", size=8.5, color=GREY, indent=0.0)

# ---------------- 2 表 B ----------------
h("2  表 B  Grad-CAM（定位与忠实度口径，同一 1,898 张）")
rows = [
    ["CAM 能量在肺掩膜内", "%.3f" % CAM["cam_energy_inside_lung_mean"], "0.255（掩膜面积）", "高于随机 4.3 个百分点"],
    ["CAM 能量在 20px 边框环", "%.3f" % CAM["cam_energy_border_mean"], "0.438（环面积）", "低于面积比例"],
    ["指向游戏命中率", "%.3f" % CAM["pointing_game_accuracy"], "0.255", "无优势"],
    ["删除曲线（CAM 顺序）", "%.4f" % CAM["deletion_auc_cam_mean"], "%.4f（随机顺序）" % CAM["deletion_auc_random_mean"], "无差异"],
]
table(["指标", "实测", "随机参照", "判读"], rows, [5.2, 2.6, 4.4, 4.0], size=8.5)
rows = []
for cls, v in CAM["per_class"].items():
    rows.append([cls, v["n"], "%.3f" % v["cam_energy_inside_lung"], "%.3f" % v["pointing_game"],
                 "%.4f" % v["deletion_auc_cam"], "%.4f" % v["deletion_auc_random"]])
table(["类别", "n", "肺内能量", "指向", "删除 AUC（CAM）", "删除 AUC（随机）"], rows,
      [3.2, 1.8, 2.6, 2.2, 3.1, 3.1], size=8.5)
para("补充诊断：150 张抽样中 CAM 峰值 86% 落在 5×5 网格中央列（纵隔），前 5 个格子仅占 0.38 能量；"
     "掩膜对齐无误（200 张中 99% 掩膜内灰度更低）。", size=8.5, color=GREY)

# ---------------- 3 表 C ----------------
h("3  表 C  证据合并：哪条证据支持哪个结论")
rows = [
    ["仅肺外输入仍得 0.9493（重训）", "肺外纹理足以分类", "「模型只看肺」"],
    ["推理期去边缘掉 0.1446", "已训练模型实际依赖肺外像素", "「边缘只是噪声」"],
    ["遮挡训练后 only-outside 升到 0.9161", "随机遮挡没有消除肺外依赖", "「遮挡训练能纠正捷径」"],
    ["仅掩膜几何得 0.9523", "肺轮廓形状本身可分类", "「纹理是唯一信息」"],
    ["CAM 三项贴随机（0.298 / 0.270 / 0.4602）", "CAM 在本模型上不定位肺野", "「热图在肺里 = 看肺」"],
    ["CAM 弥散 + 消融一致", "两者不矛盾；解释力应只由消融承担", "「CAM 与消融互相验证」"],
]
table(["证据", "能支持的结论", "不能支持的结论"], rows, [5.4, 6.0, 4.8], size=8.5)

h("4  使用规则")
para("① 对外汇报「模型看哪里」时只引表 A 的消融数字，CAM 只作为「该方法在本数据上失效」的负结果出现；"
     "② 不再用 CAM 热图做定性展示；③ 若后续要重新做定位，换逐像素遮挡或 Integrated Gradients，并在方法节先做与表 A 的一致性检验。",
     indent=0.74)

doc.save(OUT)
print("saved", OUT, os.path.getsize(OUT))