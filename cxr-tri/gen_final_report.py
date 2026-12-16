# -*- coding: utf-8 -*-
"""Consolidated project report: data audit -> frozen split -> formal baseline -> calibration /
conformal / one-shot test -> mechanism experiment -> limits and deliverables index."""
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from cxr_config import WS
EX = os.path.join(WS, "cxr-tri", "experiments")
OUT = os.path.join(WS, "胸部X线三分类项目_结题报告_v1.0.docx")

formal = json.load(open(os.path.join(EX, "p6_formal", "summary.json"), encoding="utf-8"))
arms = json.load(open(os.path.join(EX, "frozen_v2_results_norm", "same_sample_summary.json"), encoding="utf-8"))
s12 = json.load(open(os.path.join(EX, "calib_conformal", "report_S1S2.json"), encoding="utf-8"))
test = json.load(open(os.path.join(EX, "calib_conformal", "test_eval.json"), encoding="utf-8"))
occl = json.load(open(os.path.join(EX, "occl", "summary.json"), encoding="utf-8"))
corr = json.load(open(os.path.join(EX, "robustness", "corruption.json"), encoding="utf-8"))
conv = json.load(open(os.path.join(EX, "robustness", "conv20.json"), encoding="utf-8"))
lm = json.load(open(os.path.join(EX, "frozen_v2_results_norm", "low_margin_sensitivity.json"), encoding="utf-8"))

FORMAL_AUC = sum(r["pooled_oof_macro_auc"] for r in formal["per_rep"]) / len(formal["per_rep"])
FORMAL_F1 = sum(r["pooled_oof_macro_f1"] for r in formal["per_rep"]) / len(formal["per_rep"])
DELTA = {  # paired ΔAUC (full minus arm) with cluster-bootstrap CI, computed from OOF predictions
    "border": (0.0357, 0.0288, 0.0424),
    "lung": (0.0039, 0.0008, 0.0071),
    "maskonly": (0.0334, 0.0269, 0.0397),
}

NAVY = RGBColor(0x1F, 0x38, 0x64); BLUE = RGBColor(0x2E, 0x74, 0xB5)
GREY = RGBColor(0x59, 0x59, 0x59); BODY = RGBColor(0x26, 0x26, 0x26)
HDR = "1F3864"; USABLE = 16.2

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.4)
sec.top_margin = Cm(2.3); sec.bottom_margin = Cm(2.2)


def _cn(run, font="等线"):
    run.font.name = font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)


def para(t="", size=10.5, color=BODY, bold=False, before=0, after=6,
         align=WD_ALIGN_PARAGRAPH.JUSTIFY, indent=0.0, font="等线", line=1.5):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(before); pf.space_after = Pt(after); pf.line_spacing = line
    if indent:
        pf.first_line_indent = Cm(indent)
    p.alignment = align
    if t:
        r = p.add_run(t); r.font.size = Pt(size); r.font.bold = bold
        r.font.color.rgb = color; _cn(r, font)
    return p


def h(t, level=1):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(14 if level == 1 else 10)
    pf.space_after = Pt(6 if level == 1 else 4); pf.keep_with_next = True
    r = p.add_run(t); r.font.size = Pt(14 if level == 1 else 11.5); r.font.bold = True
    r.font.color.rgb = NAVY; _cn(r, "微软雅黑")


def bullets(items):
    for it in items:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(4); p.paragraph_format.line_spacing = 1.45
        r = p.add_run(it); r.font.size = Pt(10); r.font.color.rgb = BODY; _cn(r)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)
    tcPr.append(sh)


def table(headers, rows, widths, size=8.5):
    tot = sum(widths)
    if tot > USABLE:
        widths = [round(w * USABLE / tot, 2) for w in widths]
    t = doc.add_table(rows=1, cols=len(headers)); t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    for j, hd in enumerate(headers):
        c = t.rows[0].cells[j]; c.width = Cm(widths[j]); shade(c, HDR)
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


# ---------------- cover ----------------
para("胸部 X 线肺部病变三分类项目", size=11, color=GREY, after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(80)
r = p.add_run("结题报告"); r.font.size = Pt(30); r.font.bold = True; r.font.color.rgb = NAVY; _cn(r, "微软雅黑")
para("数据审计 · 冻结基线 · 校准与保形 · 机制实验 · 限度", size=12, color=BLUE, before=8, after=26,
     align=WD_ALIGN_PARAGRAPH.CENTER, font="微软雅黑")
table(["项目", "内容"], [
    ["版本", "v1.0（结题）"],
    ["数据", "Lung X-Ray Image 3,475 张 299×299 三分类；仅使用该数据集"],
    ["模型", "DenseNet121 迁移，5 折 × 3 重复，15 个折模型"],
    ["主结果", "dev 合并 OOF macro-AUC %.4f；test 一次性 macro-AUC %.4f" % (FORMAL_AUC, test["macro_auc"])],
    ["日期", "2026-12-10"],
], [3.0, 13.2], size=9)
doc.add_page_break()

# ---------------- 0 ----------------
h("0  结论摘要")
bullets([
    "数据边界：项目只使用给定 3,475 张（去重后 3,473 张参与建模）。该库是 COVID-19 Radiography Database 的三分类子集，"
    "无患者编号；Normal/Lung_Opacity 与 RSNA、Viral 与 Kaggle 在来源上几乎 1:1 绑定，因此跨来源泛化不可在内部识别。",
    "数据质量：全库同一条 JPEG 重编码管线；5 组类内完全重复；1 对跨类近重复（已隔离）；206 组来源链接歧义（287 张降为未知来源），"
    "对基线影响极小（剔除低 margin 后 AUC 变化 ≤ %.4f）。" % abs(lm["full"]["macro_auc_all"] - lm["full"]["macro_auc_margin_ge_0.01"]),
    "正式基线：dev 5 折 × 3 重复，合并 OOF macro-AUC %.4f，macro-F1 %.4f；10 轮与 20 轮无实质差异。"
    % (FORMAL_AUC, FORMAL_F1),
    "校准与不确定性：温度 T=%.4f；calib 样本外 ECE %.4f→%.4f；Mondrian 保形在 α=0.10 下覆盖率 %.4f，平均集合 %.4f，空集 %.2f%%。"
    % (s12["S1_temperature"], s12["S1_ece"]["B_out_of_sample_before"], s12["S1_ece"]["B_out_of_sample_after"],
       test["conformal"]["coverage"], test["conformal"]["mean_set_size"], test["conformal"]["frac_empty"] * 100),
    "test 一次性评估：macro-AUC %.4f（95%% CI %.4f–%.4f），覆盖率 %.4f。测试集已消耗，此结果不可重跑。"
    % (test["macro_auc"], *test["macro_auc_ci95_cluster"], test["conformal"]["coverage"]),
    "机制线索：遮挡训练在 original 上无代价（%.4f vs %.4f），但 outside_only 反而更高（%.4f vs %.4f），"
    "说明肺外捷径未被消除；lung_limited 的大幅提升混有分布内效应，不能当作「学会看肺」的证据。"
    % (occl["occl"]["eval_variants"]["original"]["macro_auc"], occl["control"]["eval_variants"]["original"]["macro_auc"],
       occl["occl"]["eval_variants"]["outside_only"]["macro_auc"], occl["control"]["eval_variants"]["outside_only"]["macro_auc"]),
])

# ---------------- 1 ----------------
h("1  范围与数据边界")
para("任务：单张胸部 X 线图分为 Normal / Lung_Opacity / Viral Pneumonia 三类。评估单位为图像，不汇总到患者。"
     "Pneumonia 阳性即 Lung_Opacity 或 Viral；病原学确诊不在数据支持范围内。", indent=0.74)
table(["能做", "不能做"], [
    ["内部同分布的三分类与校准评估", "声称跨医院/跨设备泛化（无外部数据）"],
    ["内部近重复与来源分层审计", "患者级敏感性（原始库无 ID，恢复失败）"],
    ["掩膜几何与遮挡的机制分析", "病原学或疫苗/治疗相关结论"],
    ["B 档：内部数据已支持的方法链复现", "A 档：外部验证与临床效用研究"],
], [8.2, 8.0], size=9)

# ---------------- 2 ----------------
h("2  数据审计与冻结划分")
table(["检查项", "结果"], [
    ["构成", "Normal 1,250 / Lung_Opacity 1,125 / Viral 1,100；全部 299×299 RGB，0 损坏"],
    ["重复", "5 组类内完全重复（去重 3,470）；1 对跨类 pHash≤4（两张均隔离）"],
    ["来源", "rsna 1,904 / kaggle_cxr 1,048 / unknown 523；类别与来源高度绑定"],
    ["匹配", "2,952/3,475 回溯到原始库（85.0%）；官方肺掩膜覆盖 1,898 张（54.6%）"],
    ["划分", "按 3,470 个 md5 簇分层：dev 2,431 / calib 522 / test 520；跨集合违规 0"],
    ["冻结", "frozen_v2 快照 + 15 个折模型 + 配置哈希"],
], [3.4, 12.8], size=9)
para("来源绑定是本研究最重要的结构性限制：Normal 与 Lung_Opacity 主要来自 RSNA，Viral 全部来自 Kaggle。"
     "在这批数据上，「按来源留一验证」在结构上不可行；跨库迁移实验（RSNA↔Kaggle 异常/正常）得到 0.71–0.75，"
     "说明内部 0.98 级数字包含来源可分性带来的乐观偏差。", indent=0.74)

# ---------------- 3 ----------------
h("3  正式基线与四臂")
para("协议：DenseNet121（ImageNet）、160×160、ImageNet 标准化、AdamW 1e-4、10 轮、标签平滑 0.05、无早停；"
     "5 折 × 3 重复，主指标为合并 OOF macro-AUC（按簇 bootstrap），辅以逐折均值与逐折结果。", indent=0.74)
rows = []
for arm in ["full", "lung", "border", "maskonly"]:
    a = arms[arm]
    rows.append([arm, "%.4f" % a["macro_auc_mean"], "%.4f" % a["macro_f1_mean"], a.get("n", "—")])
table(["臂", "macro-AUC", "macro-F1", "n"], rows, [4.0, 4.4, 4.4, 3.4], size=9)
para("配对差（full 减各臂）：border %+.4f [%.4f, %.4f]，lung %+.4f [%.4f, %.4f]，maskonly %+.4f [%.4f, %.4f]。"
     "full 与 lung 的差很小但 CI 不含 0；border 与 maskonly 说明肺外区域与肺掩膜几何都足以分类。"
     % (DELTA["border"][0], DELTA["border"][1], DELTA["border"][2],
        DELTA["lung"][0], DELTA["lung"][1], DELTA["lung"][2],
        DELTA["maskonly"][0], DELTA["maskonly"][1], DELTA["maskonly"][2]),
     indent=0.74)

# ---------------- 4 ----------------
h("4  稳健性补测")
rows = []
for k, v in corr.items():
    if k == "summary":
        continue
    rows.append([k, "%.4f" % v["accuracy"], "%.4f" % v["macro_auc"], "%.2f" % v.get("mrer", 0)])
table(["输入条件", "accuracy", "macro-AUC", "MRER"], rows, [4.2, 3.2, 3.4, 3.4], size=8.5)
para("20 轮收敛性：OOF macro-AUC %.4f（10 轮 %.4f），折均值 %.4f ± %.4f——轮数不是瓶颈。"
     "对噪声最脆弱（σ=0.05 时 accuracy 跌到 0.62），对对比度与轻度模糊稳健。"
     % (conv["oof_macro_auc"], conv["reference_10ep"]["oof_macro_auc"], conv["fold_mean"], conv["fold_std"]),
     indent=0.74)

# ---------------- 5 ----------------
h("5  校准、保形与一次性 test")
table(["阶段", "关键数字"], [
    ["S1 温度缩放", "T=%.4f；ECE（calib 样本外）%.4f→%.4f" % (s12["S1_temperature"],
        s12["S1_ece"]["B_out_of_sample_before"], s12["S1_ece"]["B_out_of_sample_after"])],
    ["S2 Mondrian", "q=(%.4f, %.4f, %.4f)；覆盖率 %.4f；平均集合 %.4f；空集 %.2f%%" % (
        s12["S2_q"]["0"], s12["S2_q"]["1"], s12["S2_q"]["2"], s12["S2_coverage_on_A_heldout"]["coverage"],
        s12["S2_coverage_on_A_heldout"]["mean_set_size"], s12["S2_coverage_on_A_heldout"]["frac_empty"] * 100)],
    ["S3 test", "macro-AUC %.4f；macro-F1 %.4f；accuracy %.4f；覆盖率 %.4f" % (
        test["macro_auc"], test["macro_f1"], test["accuracy"], test["conformal"]["coverage"])],
], [3.4, 12.6], size=9)
para("限度：test 上 Normal 类覆盖率 %.4f 低于名义 0.90，空集 %.2f%%；这属于「可用但不够锐利」，"
     "不通过事后调 q 来修饰。test 已消耗，后续任何模型变更需要新的独立评估。"
     % (test["conformal"]["per_class_coverage"]["Normal"], test["conformal"]["frac_empty"] * 100), indent=0.74)

# ---------------- 6 ----------------
h("6  机制实验：遮挡训练")
table(["训练臂", "original", "lung_limited", "outside_only"], [
    ["control", "%.4f" % occl["control"]["eval_variants"]["original"]["macro_auc"],
     "%.4f" % occl["control"]["eval_variants"]["lung_limited"]["macro_auc"],
     "%.4f" % occl["control"]["eval_variants"]["outside_only"]["macro_auc"]],
    ["occl", "%.4f" % occl["occl"]["eval_variants"]["original"]["macro_auc"],
     "%.4f" % occl["occl"]["eval_variants"]["lung_limited"]["macro_auc"],
     "%.4f" % occl["occl"]["eval_variants"]["outside_only"]["macro_auc"]],
], [3.4, 4.4, 4.4, 4.4], size=9)
para("解读：遮挡训练在 original 上几乎不付代价，但 outside_only 上 occl 更高，说明肺外捷径仍在；"
     "lung_limited 的跃升来自训练时见过同类分布，不能单独证明依赖转向肺内。可落地结论只有："
     "当推理端必须裁 ROI/加掩膜时，遮挡训练能提升鲁棒性；它不改变「模型仍可读肺外」的事实。", indent=0.74)

# ---------------- 7 ----------------
h("7  结论与限度")
table(["结论", "证据强度"], [
    ["内部同分布三分类性能高（0.98 级），可作可信内部基线", "强"],
    ["温度缩放与 Mondrian 保形可部署，但 Normal 覆盖偏低、空集需回退规则", "中"],
    ["肺野几何与肺外区域都足以分类；内部捷径未被消除", "强"],
    ["外部泛化、患者级敏感性、病原学结论均不可得", "限制"],
], [11.6, 4.4], size=9)

# ---------------- 8 ----------------
h("8  交付物索引")
table(["类别", "文件"], [
    ["主方案", "胸部X线三分类项目_进阶技术方案_v3.4.docx / .pdf"],
    ["审计整改", "审计整改记录_来源匹配与同样本对照_v1.0.docx"],
    ["来源专项", "胸部X线三分类_来源异质性专项报告_v1.1.docx"],
    ["正式基线", "P6正式基线_结果与四项修正_v1.0.docx"],
    ["校准与机制", "校准、保形与遮挡机制实验_执行记录_v1.0.docx"],
    ["数据与代码", "cxr-tri/（manifests、experiments、脚本、权重）"],
], [3.4, 12.6], size=8.5)
para("复现：frozen_v2 + cxr-tri 下 formal_baseline.py / calib_conformal.py / test_eval.py / arms_same.py / "
     "occl_train.py / corruption_eval.py / conv20.py；Python 3.12 + torch 2.5.1+cu121。", size=9.5, color=GREY)

doc.save(OUT)
print("saved", OUT, os.path.getsize(OUT))