# -*- coding: utf-8 -*-
"""Generate the formal-baseline memo: 正式基线结果与四项修正记录 v1.0."""
import csv
import json
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from cxr_config import WS
P6 = os.path.join(WS, "cxr-tri", "experiments", "p6_formal")
ARMS = os.path.join(WS, "cxr-tri", "experiments", "frozen_v2_results_norm")
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2")
OUT = os.path.join(WS, "P6正式基线_结果与四项修正_v1.0.docx")

NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2E, 0x74, 0xB5)
GREY = RGBColor(0x59, 0x59, 0x59)
DARK = RGBColor(0x26, 0x26, 0x26)
RED = RGBColor(0xB0, 0x30, 0x30)
BODY = "等线"
HEADS = "微软雅黑"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.4)
sec.top_margin = Cm(2.2)
sec.bottom_margin = Cm(2.0)
USABLE = 16.2

st = doc.styles["Normal"]
st.font.name = BODY
st.font.size = Pt(10.5)
st.font.color.rgb = DARK
st.element.rPr.rFonts.set(qn("w:eastAsia"), BODY)
st.paragraph_format.line_spacing = 1.45
st.paragraph_format.space_after = Pt(4)


def eastasia(run, name=BODY):
    run.font.name = name
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def para(text="", size=10.5, bold=False, color=DARK, align=None, space_before=0,
         space_after=4, indent=0.0, name=BODY, italic=False):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    pf = p.paragraph_format
    pf.space_before = Pt(space_before)
    pf.space_after = Pt(space_after)
    pf.line_spacing = 1.45
    if indent:
        pf.first_line_indent = Cm(indent)
    r = p.add_run(text)
    r.font.size = Pt(size)
    r.bold = bold
    r.italic = italic
    r.font.color.rgb = color
    eastasia(r, name)
    return p


def h1(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.size = Pt(14.5)
    r.bold = True
    r.font.color.rgb = NAVY
    eastasia(r, HEADS)
    pPr = p._p.get_or_add_pPr()
    outline = OxmlElement("w:outlineLvl")
    outline.set(qn("w:val"), "0")
    pPr.append(outline)
    return p


def h2(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    r = p.add_run(text)
    r.font.size = Pt(12)
    r.bold = True
    r.font.color.rgb = BLUE
    eastasia(r, HEADS)
    pPr = p._p.get_or_add_pPr()
    outline = OxmlElement("w:outlineLvl")
    outline.set(qn("w:val"), "1")
    pPr.append(outline)
    return p


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hexcolor)
    tcPr.append(shd)


def table(headers, rows, widths, font=9.0, header_fill="1F3864"):
    scale = min(1.0, USABLE / float(sum(widths)))
    widths = [round(w * scale, 2) for w in widths]
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    tPr = t._tbl.tblPr
    layout = OxmlElement("w:tblLayout")
    layout.set(qn("w:type"), "fixed")
    tPr.append(layout)
    tblW = OxmlElement("w:tblW")
    tblW.set(qn("w:w"), str(int(sum(widths) * 567)))
    tblW.set(qn("w:type"), "dxa")
    tPr.append(tblW)
    hdr = t.rows[0].cells
    for i, htxt in enumerate(headers):
        hdr[i].width = Cm(widths[i])
        shade(hdr[i], header_fill)
        p = hdr[i].paragraphs[0]
        p.paragraph_format.space_before = Pt(2)
        p.paragraph_format.space_after = Pt(2)
        r = p.add_run(htxt)
        r.font.size = Pt(font)
        r.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        eastasia(r)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].width = Cm(widths[i])
            p = cells[i].paragraphs[0]
            p.paragraph_format.space_before = Pt(1)
            p.paragraph_format.space_after = Pt(1)
            r = p.add_run(str(v))
            r.font.size = Pt(font)
            eastasia(r)
    return t


def bullet(text, size=10.5):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Cm(0.55)
    p.paragraph_format.first_line_indent = Cm(-0.55)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.42
    r = p.add_run("· " + text)
    r.font.size = Pt(size)
    eastasia(r)
    return p


# ---------------- data ----------------
summary = json.load(open(os.path.join(P6, "summary.json"), encoding="utf-8"))
cfg = summary["config"]
reps = summary["per_rep"]
detail = json.load(open(os.path.join(WS, ".tmp", "p6_detail.json"), encoding="utf-8"))
paired = json.load(open(os.path.join(WS, ".tmp", "paired.json"), encoding="utf-8"))
arms = {}
for a in ["full", "border", "lung", "maskonly"]:
    fp = os.path.join(ARMS, "arm_%s.json" % a)
    if os.path.exists(fp):
        arms[a] = json.load(open(fp, encoding="utf-8"))
src_rows = list(csv.DictReader(open(os.path.join(MAN, "source_table_v2.csv"), encoding="utf-8")))

# ---------------- cover ----------------
para("P6 正式基线", size=12, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, space_before=60)
para("结果与四项修正记录", size=26, bold=True, color=NAVY,
     align=WD_ALIGN_PARAGRAPH.CENTER, space_after=8, name=HEADS)
para("frozen_v2 · 5 折 × 3 重复 · 固定 10 轮 · 校准集与测试集未动用", size=11,
     color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, space_after=40)

meta = [
    ("文档版本", "v1.0"),
    ("运行日期", "2026-12-09"),
    ("数据", "frozen_v2 dev 2,431 张（Normal 874 / Lung_Opacity 787 / Viral 770）"),
    ("协议", "DenseNet121 · ImageNet 初始化与标准化 · 160×160 · AdamW 1e-4 · 10 轮 · 5 折 × 3 重复"),
    ("主要结论", "合并 OOF macro-AUC %.4f（3 次重复 %.4f–%.4f）" % (
        summary["rep_mean"]["pooled_macro_auc_mean"],
        summary["rep_mean"]["pooled_macro_auc_range"][0],
        summary["rep_mean"]["pooled_macro_auc_range"][1])),
]
t = doc.add_table(rows=0, cols=2)
t.style = "Table Grid"
t.autofit = False
for k, v in meta:
    cells = t.add_row().cells
    cells[0].width = Cm(3.2)
    cells[1].width = Cm(12.0)
    shade(cells[0], "EDF1F7")
    p0 = cells[0].paragraphs[0]
    r = p0.add_run(k)
    r.font.size = Pt(9.5)
    r.bold = True
    r.font.color.rgb = NAVY
    eastasia(r)
    p1 = cells[1].paragraphs[0]
    r = p1.add_run(v)
    r.font.size = Pt(9.5)
    eastasia(r)

doc.add_page_break()

# ---------------- 1 修正 ----------------
h1("1　本次修正的四个实现与统计问题")
para("四项修正全部落在正式基线运行之前。没有新增模型、没有新增方法模块。", size=10, color=GREY)

table(
    ["审计问题", "修正", "证据"],
    [
        ("预训练输入未做 ImageNet 标准化",
         "训练与评估统一 (x/255 − mean)/std，mean=[0.485,0.456,0.406]，std=[0.229,0.224,0.225]",
         "config.json 记录 normalize=imagenet；脚本 sha256 在案"),
        ("折均值 ± std 与合并 OOF 的 CI 混写成一个估计量",
         "分两栏：折叠均值±std（描述性）与合并 OOF 点估计＋按重复绑定簇重抽样的 95% CI（2,000 次）",
         "第 3 节两张表；OOF 逐样本概率已落盘可重算"),
        ("287 张歧义链接被误列在 excluded_reasons",
         "拆成 excluded（真正剔除 2 张跨类近重复）与 downgraded_links_not_excluded（287 张保留、来源置 unknown）",
         "split_summary_v2.json 已改；source 字段由真实来源回填"),
        ("协议未写死、OOF 缺标识",
         "5 折×3 重复、固定 10 轮、无早停；OOF 含 path/cluster/fold/rep；配置、脚本哈希、权重逐折落盘",
         "cxr-tri/experiments/p6_formal/ 下的 config/summary/oof_formal/weights"),
    ],
    widths=[4.4, 7.6, 4.2],
    font=8.8,
)
para("四臂 pilot 已用同一标准化重跑（第 5 节），pilot 与正式基线不再混用不同预处理版本。", size=9.5, color=GREY)

# ---------------- 2 数据 ----------------
h1("2　数据与划分复核")
para("frozen_v2 保留 3,473 张，隔离 2 张跨类近重复；dev %d 张、calib 522 张、test 520 张。"
     "跨集合违规复核：md5 0、同源 original 0、同类 pHash≤4 0；287 张歧义链接降级为来源未知但仍参与建模。"
     % cfg["n"], size=10)

h2("2.1　来源 × 类别（回填后的真实来源）")
table(
    ["类别", "RSNA", "Kaggle CXR", "来源未知", "合计"],
    [[r["class"], r["rsna"], r["kaggle_cxr"], r["unknown"], r["total"]] for r in src_rows],
    widths=[3.6, 3.0, 3.4, 3.4, 2.6],
)
para("类别与来源仍然近乎 1:1 绑定（Lung_Opacity 全部 RSNA，Viral 全部 Kaggle），因此跨来源留一验证在结构上不可做；"
     "所有结论限定为「同分布内部证据」。", size=9.5, color=GREY)

h2("2.2　掩膜匹配子集（四臂 pilot 的适用范围）")
para("四臂同在 1,898 张掩膜匹配样本上（Normal 755 / Lung_Opacity 609 / Viral 534）。掩膜纳入率 Normal 86.4%、"
     "Lung_Opacity 77.4%、Viral 69.4%，因此四臂数字只适用于匹配子集，不能替代本节的全量 dev 基线。", size=10)
para("待做：剔除 margin<0.01 的 18 组歧义链接后的敏感性分析（不阻塞基线）。", size=9.5, color=RED)

# ---------------- 3 结果 ----------------
h1("3　正式基线结果")
h2("3.1　每次重复的汇总（三个估计量分列）")
rows = []
for m in reps:
    rows.append([
        "rep%d" % m["rep"],
        "%.4f ± %.4f" % (m["fold_macro_auc_mean"], m["fold_macro_auc_std"]),
        "%.6f" % m["pooled_oof_macro_auc"],
        "[%.4f, %.4f]" % (m["pooled_oof_ci95_cluster"][0], m["pooled_oof_ci95_cluster"][1]),
        "%.4f" % m["pooled_oof_macro_f1"],
    ])
rows.append(["3 次重复均值",
             "%.4f ± %.4f" % (summary["rep_mean"]["fold_macro_auc_mean"], summary["rep_mean"]["fold_macro_auc_std"]),
             "%.6f" % summary["rep_mean"]["pooled_macro_auc_mean"],
             "%.4f–%.4f（范围）" % (summary["rep_mean"]["pooled_macro_auc_range"][0],
                                   summary["rep_mean"]["pooled_macro_auc_range"][1]),
             "%.4f" % summary["rep_mean"]["pooled_macro_f1_mean"]])
table(["重复", "折间 macro-AUC（均值 ± std）", "合并 OOF macro-AUC", "合并 OOF 95% CI（簇 bootstrap）", "合并 OOF macro-F1"],
      rows, widths=[2.2, 4.4, 3.6, 4.6, 3.0], font=8.8)
para("读法：第一栏是「单折之间的波动」，第二栏是「把 5 折拼成一份预测时的整体水平」，第三栏是「该整体水平在重复绑定簇重抽样下的不确定性」。"
     "三者不是同一个估计量，不能写成同一个「均值±标准差及 CI」。", size=9.5, color=GREY)

h2("3.2　逐折明细（15 次训练）")
frows = []
for m in reps:
    for f in m["folds"]:
        frows.append(["r%d·f%d" % (f["rep"], f["fold"]), "%.4f" % f["macro_auc"], "%.4f" % f["macro_f1"]])
table(["重复·折", "macro-AUC", "macro-F1"], frows, widths=[3.0, 3.4, 3.4], font=8.8)
lo = min(f["macro_auc"] for m in reps for f in m["folds"])
hi = max(f["macro_auc"] for m in reps for f in m["folds"])
para("逐折 macro-AUC 范围 %.4f–%.4f，无单折塌陷，划分与训练都稳定。" % (lo, hi), size=9.5, color=GREY)

h2("3.3　分类别表现（rep0 合并 OOF）")
c0 = detail["0"]["confusion"]
table(["类别", "召回", "被判为 Normal", "被判为 Lung_Opacity", "被判为 Viral"],
      [["Normal", "%.4f" % detail["0"]["recall"][0], c0[0][0], c0[0][1], c0[0][2]],
       ["Lung_Opacity", "%.4f" % detail["0"]["recall"][1], c0[1][0], c0[1][1], c0[1][2]],
       ["Viral", "%.4f" % detail["0"]["recall"][2], c0[2][0], c0[2][1], c0[2][2]]],
      widths=[3.0, 2.6, 3.2, 3.6, 3.0], font=8.8)
para("错误集中在 Normal 与 Lung_Opacity 之间（轻度阴影与正常肺边界本就模糊），Viral 几乎不与另两类混淆；"
     "这与「病毒性肺炎的弥漫性改变更醒目」一致，但病毒类同时只来自 Kaggle 一个来源，不能当作独立证据。", size=9.5, color=GREY)

# ---------------- 4 pilot 对比 ----------------
h1("4　与 pilot 的关系")
if "full" in arms:
    pilot = arms["full"]
    para("标准化后的四臂 pilot（同 1,898 张、同折、3 轮）full 臂为 %.4f ± %.4f，与正式基线 %.4f 接近；"
         "差异来自样本范围（1,898 vs 2,431）、训练轮数（3 vs 10）与统计口径，不能当作「标准化提升了多少」。"
         % (pilot["macro_auc_mean"], pilot["macro_auc_std"], summary["rep_mean"]["pooled_macro_auc_mean"]), size=10)
para("pilot 的用途只有一个：在同一批样本上回答「去掉某部分像素还剩多少信息」。它不进入正式结果表。", size=10)

# ---------------- 5 四臂 ----------------
h1("5　四臂 pilot（标准化后复跑）")
if arms:
    rows = []
    for a, label in [("full", "A 完整图"), ("lung", "C 仅肺野"), ("border", "B 仅边缘环"), ("maskonly", "F 仅二值掩膜")]:
        if a in arms:
            m = arms[a]
            rows.append([label, "%.4f ± %.4f" % (m["macro_auc_mean"], m["macro_auc_std"]),
                         "[%.4f, %.4f]" % (m["macro_auc_ci95"][0], m["macro_auc_ci95"][1]),
                         "%.4f" % m["macro_f1_mean"]])
    table(["输入", "macro-AUC（5 折均值 ± std）", "95% CI（合并 OOF）", "macro-F1"], rows,
          widths=[4.2, 5.2, 4.6, 3.0], font=8.8)
    para("配对比较（同一样本、同一重抽样，full 减该臂）：", size=10, space_before=6)
    prow = []
    for k, label in [("border", "full − B 仅边缘环"), ("lung", "full − C 仅肺野"), ("maskonly", "full − F 仅二值掩膜")]:
        d0, l, h = paired[k]
        prow.append([label, "%+.4f" % d0, "[%+.4f, %+.4f]" % (l, h)])
    table(["配对差值", "Δ macro-AUC", "95% CI（配对簇 bootstrap）"], prow, widths=[6.4, 4.4, 6.0], font=8.8)
    para("full 显著优于边缘臂与掩膜臂（CI 不含 0）；相对肺野臂只高 0.0039（CI 0.0008–0.0071），"
         "说明肺野内信息已足以接近 full，肺外成分的增量很小，但「足够分类」与「模型实际在用」仍是两件事。", size=9.5, color=GREY)
    para("四臂只是掩膜匹配子集、且 3 轮未收敛；数值用于判断「信息在哪里」，不用于报告性能。"
         "F 臂（仅二值掩膜）依旧很高，说明掩膜几何本身与类别强相关，这是后续机制研究的主线。", size=9.5, color=GREY)
else:
    para("四臂复跑结果尚未生成。", size=10, color=RED)

# ---------------- 6 限度 ----------------
h1("6　这次基线能说什么、不能说什么")
for txt in [
    "能说：在这批数据、这个划分、这个协议下，DenseNet121 的合并 OOF macro-AUC 约 0.984–0.985，"
    "三次重复之间波动小于 0.002，单折最差 0.978——训练稳定，不是靠某一次运气。",
    "能说：错误集中在 Normal 与 Lung_Opacity，Viral 几乎不误判，与类别可分性的直觉一致。",
    "不能说：0.98 等于临床可用。数据内部同分布、类别与来源绑定、无外部验证，任何「泛化」表述都超出证据。",
    "不能说：模型在看病灶。四臂 pilot 显示边缘与掩膜几何都携带强信号；遮挡评估又混有分布外效应。"
    "要回答「看哪里」，需要训练期随机遮挡肺外区域的对照实验，而那是正式基线之后的工作。",
    "不能说：校准与保形已完成。calib 522 张与 test 520 张在本轮完全没有参与，温度缩放与 Mondrian 尚未运行。",
]:
    bullet(txt, size=10)

# ---------------- 7 交接 ----------------
h1("7　交接：下一步只做四件事")
table(
    ["步骤", "内容", "产物", "判据"],
    [
        ("S1", "在 calib 上做温度缩放，报告 ECE 与可靠性图（不得回看 dev 调参）", "温度参数 T、校准后 ECE", "ECE ≤ 0.05"),
        ("S2", "Mondrian 保形：按类分别取分位数，报告覆盖率与集合大小", "q_c、覆盖率（带 CI）", "α=0.1 时覆盖率 0.88–0.92，平均集合 ≤ 2.2"),
        ("S3", "在冻结全部决策后，对 test 做唯一一次评估", "test 指标（一次性）", "macro-AUC ≥ 0.88，且不因结果修改任何设置"),
        ("S4", "训练期随机遮挡肺外区域的对照实验（机制问题，不是方法升级）", "遮挡训练 vs 原训练的对照表", "看肺内信息是否被模型真正使用"),
    ],
    widths=[1.3, 9.2, 4.2, 4.6],
    font=8.8,
)
para("顺序不能颠倒：S1/S2 只碰 calib；S3 一旦执行即封存；S4 属解释性研究，可与 S3 并行但不得改动 S3 的任何设置。", size=9.5, color=GREY)

# ---------------- 8 复现 ----------------
h1("8　复现")
para("运行环境：Windows · Python 3.12 · torch 2.5.1+cu121 · CUDA 12.1 · RTX 4060 Laptop 8 GB。", size=10)
para("命令（PowerShell）：", size=10)
p = doc.add_paragraph()
p.paragraph_format.left_indent = Cm(0.4)
p.paragraph_format.space_before = Pt(2)
p.paragraph_format.space_after = Pt(4)
r = p.add_run('$env:PYTHONPATH=".venv-cu\\Lib\\site-packages;.venv-cxr\\Lib\\site-packages"\n'
              '$env:TORCH_HOME=".tmp\\torch"\n'
              'python cxr-tri\\formal_baseline.py')
r.font.name = "Consolas"
r.font.size = Pt(8.5)
para("脚本 sha256：%s" % cfg["script_sha256"], size=9)
para("落盘清单：config.json（协议与哈希）、summary.json（每重复汇总与逐折）、oof_formal.csv（逐样本 path/cluster/fold/rep/概率）、"
     "weights/formal_r{rep}_f{fold}.pt（15 个权重）。凭这四类文件可独立重算 AUC、CI、混淆矩阵。", size=9.5)

doc.save(OUT)
print("saved", OUT)
print("tables", len(doc.tables), "paras", len(doc.paragraphs))