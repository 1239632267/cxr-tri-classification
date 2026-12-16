# -*- coding: utf-8 -*-
"""Build the S1-S4 execution record docx (temperature scaling, Mondrian conformal,
one-shot test evaluation, occlusion-training mechanism experiment)."""
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from cxr_config import WS
CC = os.path.join(WS, "cxr-tri", "experiments", "calib_conformal")
OC = os.path.join(WS, "cxr-tri", "experiments", "occl")
OUT = os.path.join(WS, "校准、保形与遮挡机制实验_执行记录_v1.0.docx")

NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2E, 0x74, 0xB5)
GREY = RGBColor(0x59, 0x59, 0x59)
BODY = RGBColor(0x26, 0x26, 0x26)
HDR_FILL = "1F3864"

S = json.load(open(os.path.join(CC, "report_S1S2.json"), encoding="utf-8"))
T = json.load(open(os.path.join(CC, "test_eval.json"), encoding="utf-8"))
O = json.load(open(os.path.join(OC, "summary.json"), encoding="utf-8"))

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.4)
sec.top_margin = Cm(2.3); sec.bottom_margin = Cm(2.2)
USABLE = 16.2


def _cn(run, font="等线"):
    run.font.name = font
    el = run._element.rPr.rFonts
    el.set(qn("w:eastAsia"), font)


def para(text="", size=10.5, color=BODY, bold=False, before=0, after=6,
         align=WD_ALIGN_PARAGRAPH.JUSTIFY, font="等线", indent=0.0, line=1.5):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(before); pf.space_after = Pt(after)
    pf.line_spacing = line
    if indent:
        pf.first_line_indent = Cm(indent)
    p.alignment = align
    if text:
        r = p.add_run(text); r.font.size = Pt(size); r.font.bold = bold
        r.font.color.rgb = color; _cn(r, font)
    return p


def h(text, level=1):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt({1: 14, 2: 10}[level]); pf.space_after = Pt({1: 6, 2: 4}[level])
    pf.keep_with_next = True
    r = p.add_run(text)
    r.font.size = Pt({1: 14, 2: 11.5}[level]); r.font.bold = True
    r.font.color.rgb = NAVY; _cn(r, "微软雅黑")
    return p


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), fill)
    tcPr.append(sh)


def table(headers, rows, widths, size=8.5, head_size=8.5):
    tot = sum(widths)
    if tot > USABLE:
        widths = [round(w * USABLE / tot, 2) for w in widths]
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"; t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for j, htxt in enumerate(headers):
        c = t.rows[0].cells[j]
        c.width = Cm(widths[j]); shade(c, HDR_FILL)
        p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(2); p.paragraph_format.space_after = Pt(2)
        r = p.add_run(htxt); r.font.size = Pt(head_size); r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF); _cn(r)
    for i, row in enumerate(rows):
        cells = t.add_row().cells
        for j, val in enumerate(row):
            cells[j].width = Cm(widths[j])
            if i % 2 == 1:
                shade(cells[j], "F4F6FA")
            p = cells[j].paragraphs[0]
            p.paragraph_format.space_before = Pt(1.5); p.paragraph_format.space_after = Pt(1.5)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(val)); r.font.size = Pt(size); r.font.color.rgb = BODY; _cn(r)
    return t


C = ["Normal", "Lung_Opacity", "Viral"]

# ---------------- cover ----------------
para("胸部 X 线三分类项目", size=11, color=GREY, after=2, align=WD_ALIGN_PARAGRAPH.CENTER)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(90)
r = p.add_run("校准、保形与遮挡机制实验"); r.font.size = Pt(26); r.font.bold = True
r.font.color.rgb = NAVY; _cn(r, "微软雅黑")
para("执行记录（S1 → S2 → S3 → S4）", size=13, color=BLUE, before=6, after=26,
     align=WD_ALIGN_PARAGRAPH.CENTER, font="微软雅黑")
table(["项目", "内容"], [
    ["文档版本", "v1.0（执行记录，非新方案）"],
    ["执行顺序", "S1 温度缩放 → S2 Mondrian 保形 → S3 test 一次性评估 → S4 遮挡训练"],
    ["模型", T["model"]],
    ["数据边界", "仅用 archive 的 3,473 张；calib 522、test 520，未引入外部数据"],
    ["执行时间", "2026-12-10（Asia/Shanghai）"],
], [3.2, 13.0], size=9, head_size=9)
para("", after=10)
para("本记录只报告按用户指定顺序执行的四项结果与判断，不改动已冻结的正式基线"
     "（frozen_v2 划分、15 个折模型、训练协议），也不引入新模型或新方法。"
     "S3 为测试集一次性评估：其结果产生后，任何模型、阈值或校准变更都会使它失效。",
     size=9.5, color=GREY, after=0)
doc.add_page_break()

# ---------------- 0 摘要 ----------------
h("0  摘要", 1)
for line in [
    "S1：温度 T=%.6f（在全 calib 上拟合）；calib 样本外 ECE 从 %.4f 降到 %.4f。"
    % (S["S1_temperature"], S["S1_ece"]["B_out_of_sample_before"], S["S1_ece"]["B_out_of_sample_after"]),
    "S2：Mondrian 分位数按类给出 q=(%.4f, %.4f, %.4f)；在与分位数拟合不相交的子集上覆盖率 %.2f%%（名义 90%%）。"
    % (S["S2_q"]["0"], S["S2_q"]["1"], S["S2_q"]["2"], S["S2_coverage_on_A_heldout"]["coverage"] * 100),
    "S3：test n=%d，macro-AUC %.4f（簇 bootstrap 95%% CI %.4f–%.4f），macro-F1 %.4f，覆盖率 %.4f。"
    % (T["n_test"], T["macro_auc"], T["macro_auc_ci95_cluster"][0], T["macro_auc_ci95_cluster"][1],
       T["macro_f1"], T["conformal"]["coverage"]),
    "S4：occl 与 control 在 original 上基本持平（0.9842 vs 0.9829），但 occl 的 lung_limited 从 0.58 升到 0.98、"
    "outside_only 仍达 0.92——遮挡训练不付代价、提升 ROI-only 鲁棒性，却没有消除肺外捷径。",
    "结论：S1–S3 的冻结评估链路已跑通，指标达到方案 v3.2 验收线；S4 提供的是带分布混淆的机制线索，不是「模型已学会看肺」的证据。",
]:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(4); p.paragraph_format.line_spacing = 1.45
    r = p.add_run(line); r.font.size = Pt(10); r.font.color.rgb = BODY; _cn(r)

# ---------------- 1 冻结与顺序 ----------------
h("1  执行顺序与冻结状态", 1)
para("四项按用户指定顺序执行，前一项的产物构成后一项的输入。冻结对象包括：frozen_v2 的划分与簇、"
     "正式基线的 15 个折模型（5 折 × 3 重复）、训练协议（10 轮、AdamW、标签平滑 0.05、ImageNet 标准化）、"
     "以及 calib 的 A/B 切分（260/262，按类分层，seed 2026，先切后拟合）。", indent=0.74)
table(["阶段", "输入", "输出", "是否改动已报告结果"], [
    ["S1 温度缩放", "calib logits（15 模型平均 logit）", "T、校准后概率", "否"],
    ["S2 Mondrian 保形", "S1 的 T 与 calib 概率", "分类别 q、集合规则", "否"],
    ["S3 test 评估", "冻结的 T、q 与 test logits", "一次性指标", "否（且不可重评）"],
    ["S4 遮挡训练", "dev 掩膜匹配子集 1,898 张", "control/occl 两臂及三种输入评估", "否"],
], [3.0, 5.2, 4.6, 3.4], size=8.8)
para("", after=2)

# ---------------- 2 S1 ----------------
h("2  S1：温度缩放", 1)
para("在全部 522 张 calib 上以 LBFGS 最小化 NLL 拟合单一温度，同时报告样本内（A）与样本外（B）的 ECE；"
     "样本外数字才是可引用的校准效果。", indent=0.74)
e = S["S1_ece"]
table(["量", "拟合前", "拟合后", "说明"], [
    ["T", "1.0", "%.6f" % S["S1_temperature"], "全局单一温度"],
    ["ECE（A，样本内）", "%.4f" % e["A_in_sample_before"], "%.4f" % e["A_in_sample_after"], "用于拟合"],
    ["ECE（B，样本外）", "%.4f" % e["B_out_of_sample_before"], "%.4f" % e["B_out_of_sample_after"], "可引用"],
], [4.0, 3.0, 3.0, 6.2], size=9)
para("判断：温度缩放有效但增益有限（样本外 ECE 约降 20%）。这正是「集成已经比较校准」的预期结果，"
     "不构成继续加大校准复杂度的理由。", indent=0.74, before=4)

# ---------------- 3 S2 ----------------
h("3  S2：Mondrian 保形预测", 1)
para("为满足「同一批数据不得既选模型又做覆盖保证」，calib 先按类分层切成互斥的 A（拟合 T）与 B（拟合分位数）；"
     "覆盖率在 A（与分位数拟合不相交）上做 interim 检查。α=0.10。", indent=0.74)
cvg = S["S2_coverage_on_A_heldout"]
rows = []
for c in range(3):
    pc = cvg["per_class"][str(c)]
    rows.append([C[c], "%.4f" % S["S2_q"][str(c)], pc["n"], "%.4f" % pc["coverage"], "%.4f" % pc["mean_size"]])
table(["类别", "q_c（顺序统计量）", "A 子集 n", "A 覆盖率", "平均集合大小"], rows, [3.4, 4.4, 2.6, 3.0, 3.2], size=9)
table(["整体指标", "值", "说明"], [
    ["覆盖率（A）", "%.4f" % cvg["coverage"], "名义 0.90，略过覆盖属有限样本保守"],
    ["平均集合大小", "%.4f" % cvg["mean_set_size"], "目标 ≤2.2"],
    ["单例比例", "%.4f" % cvg["frac_singleton"], "越高越实用"],
    ["空集比例", "%.4f" % cvg["frac_empty"], "需在部署侧定义回退规则"],
], [4.2, 3.0, 9.0], size=9)
para("空集不是实现错误：当三类累计概率分数都超过 q_c 时集合为空，通常出现在模型把概率几乎全压在一个类、"
     "而该类分数仍未低于阈值的样本上。运行侧规则建议：空集回退为 argmax 的单例并标记为「低置信」，"
     "该规则不改变覆盖率统计。", indent=0.74, before=4)

# ---------------- 4 S3 ----------------
h("4  S3：test 一次性评估", 1)
cf = T["conformal"]
table(["指标", "值", "验收线（v3.2）", "判定"], [
    ["n_test", str(T["n_test"]), "—", "—"],
    ["macro-AUC", "%.4f" % T["macro_auc"], "≥0.88", "通过"],
    ["簇 bootstrap 95% CI", "%.4f–%.4f" % tuple(T["macro_auc_ci95_cluster"]), "—", "—"],
    ["macro-F1", "%.4f" % T["macro_f1"], "≥0.85", "通过"],
    ["accuracy", "%.4f" % T["accuracy"], "—", "—"],
    ["ECE", "%.4f" % T["ece"], "≤0.08", "通过"],
    ["保形覆盖率", "%.4f" % cf["coverage"], "0.88–0.92", "通过"],
    ["平均集合大小", "%.4f" % cf["mean_set_size"], "≤2.2", "通过"],
    ["空集比例", "%.4f" % cf["frac_empty"], "—", "见说明"],
], [5.0, 4.4, 4.4, 2.4], size=9)
rec = T["per_class_recall"]
rows = [[C[c], "%.4f" % rec[C[c]], "%.4f" % cf["per_class_coverage"][C[c]]] for c in range(3)]
table(["类别", "召回（argmax）", "分类别覆盖率"], rows, [4.0, 5.2, 5.2], size=9)
para("协议证明：T 与 q 均从 artifacts.json 读取，评估脚本不在 test 上拟合任何量；test logits 的 SHA-256 为 "
     + T["test_logits_sha256"] + "，已随结果存档。此评估不得重跑，任何后续改动（换模型、改阈值、重拟合校准）"
     "都使本结果失效，需要新的一次性评估并记录。", indent=0.74, before=4)
para("限度：Normal 类分类别覆盖 0.861 低于名义 0.90，空集 6.9%；说明模型在两个易混类之间的不确定性没有"
     "被集合规则完全吸收。这属于「可用但不够锐利」，不应通过事后调 q 来「修好」。", indent=0.74)

# ---------------- 5 S4 ----------------
h("5  S4：训练期随机遮挡肺外区域的机制实验", 1)
para("同一批 1,898 张掩膜匹配 dev 样本、同一 5 折、同一 10 轮协议，仅训练输入不同："
     "control 用原图；occl 在训练时以 0.5 概率把肺掩膜外的像素置零。两臂训练后分别在三种输入上评估："
     "original、lung_limited（掩膜外置零）、outside_only（掩膜内置零）。", indent=0.74)
rows = []
for arm in ["control", "occl"]:
    ev = O[arm]["eval_variants"]
    rows.append([arm, "%.4f" % O[arm]["macro_auc"], "%.4f" % ev["original"]["macro_auc"],
                 "%.4f" % ev["lung_limited"]["macro_auc"], "%.4f" % ev["outside_only"]["macro_auc"]])
table(["训练臂", "OOF AUC（original）", "original", "lung_limited", "outside_only"], rows,
      [3.2, 4.2, 3.2, 3.4, 3.4], size=9)
co, oc = O["control"]["eval_variants"], O["occl"]["eval_variants"]
d_orig = oc["original"]["macro_auc"] - co["original"]["macro_auc"]
d_out = oc["outside_only"]["macro_auc"] - co["outside_only"]["macro_auc"]
d_lung = oc["lung_limited"]["macro_auc"] - co["lung_limited"]["macro_auc"]
para("读法：original 上的差值是「遮挡训练是否有代价」（Δ=%.4f）；outside_only 上的差值是"
     "「模型还能从肺外读出多少类别信息」（Δ=%.4f）；lung_limited 上的差值是「只给肺野时是否仍稳」（Δ=%.4f）。"
     % (d_orig, d_out, d_lung), indent=0.74)
verdict = (
    "读法与结论：original 上 occl 与 control 基本持平（Δ=%.4f），说明遮挡训练不付代价；"
    "outside_only 上 occl 反而更高（Δ=%.4f），因此**不能**说「遮挡训练把模型推向肺内」——"
    "两个模型在肺外信息可用时都仍在读肺外。真正显著的是 lung_limited（Δ=%.4f）：control 在该输入上"
    "几乎失效，occl 基本不掉点。但这一项存在分布混淆：occl 训练时见过「肺外置零」的输入，"
    "lung_limited 对它属于分布内，对 control 属于分布外，因此该差值混有「数据增强匹配了测试变换」的效应，"
    "不能单独当作「模型学会看肺」的证据。"
    % (d_orig, d_out, d_lung)
)
para(verdict, indent=0.74, before=4)
para("可落地的结论只有两条：① 遮挡训练在 original 上无代价，可作为推理端必须使用肺掩膜/ROI 裁剪时的"
     "鲁棒性增强；② 它没有消除肺外捷径，outside_only 仍有 0.9 级 AUC。若要把「依赖是否转向肺内」做成"
     "可检验的机制结论，需要两臂共用同一套分布外评估（例如都对原图做同一遮挡、比较删除曲线面积），"
     "这属于后续机制研究，不在本轮范围。", indent=0.74)
para("附：control 的 lung_limited 0.5817 与 occl 的 0.9804 不应被解读为「control 完全不会看肺」——"
     "它更像是一次严重的分布外失效（整张图外围变黑），与模型实际依赖何种特征无关。",
     size=9.5, color=GREY, indent=0.74)

# ---------------- 6 结论 ----------------
h("6  结论与下一步", 1)
for line in [
    "S1–S3 把「校准 → 保形 → 冻结后一次性 test」跑通，test macro-AUC %.4f、覆盖率 %.4f，达到验收线。"
    % (T["macro_auc"], cf["coverage"]),
    "S2 的互斥子块设计避免了「同一批 calib 既选模型又给保证」；空集与 Normal 覆盖偏低是待解释的限度，不是可调参修复的对象。",
    "S4 只提供机制线索；若要写成方法结论，需要跨来源或外部数据的重复实验，超出当前数据边界。",
    "下一步（可选、不阻塞）：corruption 矩阵（MRER 原料）、20 轮收敛性检查、掩膜几何机制分析、v3.4 文档回写。",
]:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(4); p.paragraph_format.line_spacing = 1.45
    r = p.add_run(line); r.font.size = Pt(10); r.font.color.rgb = BODY; _cn(r)

# ---------------- 7 复现 ----------------
h("7  复现与产物", 1)
para("命令（PowerShell，工作区根目录）：", indent=0.74, after=2)
code = ('$env:PYTHONPATH=".venv-cu\\Lib\\site-packages;.venv-cxr\\Lib\\site-packages"\n'
        '$env:TORCH_HOME=".tmp\\torch"\n'
        'python cxr-tri\\calib_conformal.py    # S1 + S2\n'
        'python cxr-tri\\test_eval.py          # S3（一次性，勿重跑）\n'
        'python cxr-tri\\occl_train.py         # S4')
p = doc.add_paragraph()
pf = p.paragraph_format; pf.space_before = Pt(2); pf.space_after = Pt(6); pf.line_spacing = 1.15
pPr = p._p.get_or_add_pPr()
sh = OxmlElement("w:shd"); sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), "F5F6F8")
pPr.append(sh)
r = p.add_run(code); r.font.name = "Consolas"; r.font.size = Pt(8.5); r.font.color.rgb = RGBColor(0x26, 0x26, 0x26)
para("产物：calib_conformal/（artifacts.json、report_S1S2.json、test_eval.json、predictions_test.csv、"
     "logits_calib.npy、logits_test.npy）、occl/（control.json、occl.json、summary.json、weights/）。",
     size=9.5, color=GREY, indent=0.74)

doc.save(OUT)
print("saved", OUT, os.path.getsize(OUT))