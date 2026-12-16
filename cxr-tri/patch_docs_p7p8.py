# -*- coding: utf-8 -*-
"""Write P7/P8 ablation results into the plan (v3.8) and the final report (v1.4)."""
import copy
import json
import os

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from cxr_config import WS
EXP = os.environ.get("CXR_EXP", os.path.join(WS, "cxr-tri", "experiments"))
PLAN_SRC = os.environ.get("CXR_PLAN_SRC", os.path.join(WS, "胸部X线三分类项目_进阶技术方案_v3.7.docx"))
PLAN_OUT = os.environ.get("CXR_PLAN_OUT", os.path.join(WS, "胸部X线三分类项目_进阶技术方案_v3.8.docx"))
REP_SRC = os.environ.get("CXR_REP_SRC", os.path.join(WS, "胸部X线三分类项目_结题报告_v1.3.docx"))
REP_OUT = os.environ.get("CXR_REP_OUT", os.path.join(WS, "胸部X线三分类项目_结题报告_v1.4.docx"))

S7 = json.load(open(os.path.join(EXP, "p7", "summary.json"), encoding="utf-8"))
S8 = json.load(open(os.path.join(EXP, "p8", "summary.json"), encoding="utf-8"))
CORR_PATH = os.path.join(EXP, "p8", "corruption.json")
C8 = json.load(open(CORR_PATH, encoding="utf-8")) if os.path.exists(CORR_PATH) else None
A7 = S7["arms"]
A8 = S8["arms"]

ARMS7 = ["abn", "roi", "full"]
LBL7 = {
    "single": "单任务（DenseNet121，P6 rep0）",
    "abn": "+ 异常二分类粗头",
    "roi": "+ ROI 裁剪（官方掩膜 bbox）",
    "full": "全量（ROI + 异常头 + 一致性 + 分割头）",
}
SHORT7 = {"abn": "异常头", "roi": "ROI 裁剪", "full": "全量"}
ARMS8 = ["none", "randaug", "fact", "mixstyle"]
CMP8 = ["randaug", "fact", "mixstyle"]
LBL8 = {
    "none": "无增强（复用 P6 rep0）",
    "randaug": "RandAugment",
    "fact": "FACT（幅度插值，β=0.1）",
    "mixstyle": "MixStyle（denseblock2，p=0.3）",
}
SHORT8 = {"randaug": "RandAugment", "fact": "FACT", "mixstyle": "MixStyle"}
VARIANTS = ["gauss_0.02", "gauss_0.05", "gauss_0.10",
            "blur_1", "blur_2", "contrast_0.6", "contrast_1.5", "jpeg_30"]


def set_text(p, s):
    pPr = p._p.pPr
    rPr = None
    for r in p._p.findall(qn("w:r")):
        if rPr is None and r.find(qn("w:rPr")) is not None:
            rPr = r.find(qn("w:rPr"))
    for child in list(p._p):
        if child is pPr:
            continue
        p._p.remove(child)
    run = OxmlElement("w:r")
    if rPr is not None:
        run.append(rPr.__deepcopy__(True))
    t = OxmlElement("w:t")
    t.set(qn("xml:space"), "preserve")
    t.text = s
    run.append(t)
    p._p.append(run)


def cell_set(c, s):
    ps = c.paragraphs
    for p in ps[1:]:
        p._p.getparent().remove(p._p)
    set_text(ps[0], s)


STRIP_TAGS = {qn("w:bookmarkStart"), qn("w:bookmarkEnd"), qn("w:commentRangeStart"),
              qn("w:commentRangeEnd"), qn("w:lastRenderedPageBreak")}


def strip_el(el):
    for child in list(el.iter()):
        if child.tag in STRIP_TAGS:
            parent = child.getparent()
            if parent is not None:
                parent.remove(child)
    return el


def clone_para(template_p, text):
    el = strip_el(copy.deepcopy(template_p._p))
    p = Paragraph(el, template_p._parent)
    set_text(p, text)
    return p


def clone_table(template_tbl, rows):
    el = strip_el(copy.deepcopy(template_tbl._tbl))
    tbl = Table(el, template_tbl._parent)
    assert len(rows) == len(tbl.rows), (len(rows), len(tbl.rows))
    for i, row in enumerate(rows):
        assert len(row) == len(tbl.columns), (i, len(row), len(tbl.columns))
        for j, val in enumerate(row):
            cell_set(tbl.rows[i].cells[j], val)
    for i, row in enumerate(tbl.rows):
        trPr = row._tr.get_or_add_trPr()
        trPr.append(OxmlElement("w:cantSplit"))
        if i == 0:
            trPr.append(OxmlElement("w:tblHeader"))
    return tbl


def find_p(doc, prefix):
    for p in doc.paragraphs:
        if p.text.strip().startswith(prefix):
            return p
    raise KeyError(prefix)


def find_table_by_header(doc, *headers):
    want = set(headers)
    for tbl in doc.tables:
        have = {c.text.strip() for c in tbl.rows[0].cells}
        if want <= have:
            return tbl
    raise KeyError(headers)


def f4(x):
    return "%.4f" % x


def dsig(d):
    lo, hi = d["ci95"]
    return "%+.4f [%+.4f, %+.4f]（p=%.4f）" % (d["delta_macro_auc"], lo, hi, d["p_boot"])


def stat_phrase(d):
    lo, hi = d["ci95"]
    return "ΔAUC %+.4f（95%% CI %+.4f–%+.4f，p=%.4f）" % (
        d["delta_macro_auc"], lo, hi, d["p_boot"])


def judge(A, key, arms, short, baseline):
    hi = [a for a in arms if A[a][key]["ci95"][0] > 0]
    lo = [a for a in arms if A[a][key]["ci95"][1] < 0]
    if not hi and not lo:
        return "三臂的 95%% CI 均包含 0，没有任何一臂的差异达到统计显著，不改变「%s为主配置」的结论。" % baseline
    parts = []
    if hi:
        parts.append("显著高于%s的是：%s" % (baseline, "、".join(short[a] for a in hi)))
    if lo:
        parts.append("显著低于%s的是：%s" % (baseline, "、".join(short[a] for a in lo)))
    return "；".join(parts) + "。"


def pair_sentence(A, key, arms, labels):
    return "；".join("%s %s" % (labels[a], stat_phrase(A[a][key])) for a in arms)


# ---------- metrics -> text ----------
p7_judge = judge(A7, "vs_single", ARMS7, SHORT7, "单任务")
p7_text = ("相对单任务基线（合并 OOF macro-AUC %s），三臂的配对差值：%s。%s"
           % (f4(A7["single"]["pooled_macro_auc"]), pair_sentence(A7, "vs_single", ARMS7, LBL7), p7_judge))

p8_judge = judge(A8, "vs_none", CMP8, SHORT8, "无增强")
p8_text = ("相对无增强基线（合并 OOF macro-AUC %s），三臂的配对差值：%s。%s"
           % (f4(A8["none"]["pooled_macro_auc"]), pair_sentence(A8, "vs_none", CMP8, LBL8), p8_judge))

c_text = ""
if C8 is not None:
    mrer_txt = "、".join("%s %.2f" % (LBL8[a].split("（")[0], C8[a]["summary"]["mean_mrer"])
                        for a in ARMS8)
    worst_info = []
    worst_names = []
    worst_acc = []
    for a in ARMS8:
        vals = C8[a]
        w = min(VARIANTS, key=lambda v: vals[v]["accuracy"])
        worst_names.append(w)
        worst_acc.append(vals[w]["accuracy"])
    worst_txt = "四臂最差条件均为 %s（accuracy %.4f–%.4f）" % (
        worst_names[0], min(worst_acc), max(worst_acc)) if len(set(worst_names)) == 1 else (
        "各臂最差条件为 " + "、".join("%s:%s" % (LBL8[a].split("（")[0], worst_names[i])
                                      for i, a in enumerate(ARMS8)))
    none_m = C8["none"]["summary"]["mean_mrer"]
    better = [a for a in ["randaug", "fact", "mixstyle"] if C8[a]["summary"]["mean_mrer"] < none_m]
    if better and len(better) == 3:
        gaps = [none_m - C8[a]["summary"]["mean_mrer"] for a in better]
        if max(gaps) - min(gaps) < 1e-9:
            c_judge = ("三臂的平均 MRER 均低于无增强，降幅均为 %.2f（MRER 的 %.1f%%）；"
                       "该矩阵为同一脚本重算，仅作横向比较，未对差做显著性检验。"
                       % (min(gaps), 100.0 * min(gaps) / none_m))
        else:
            c_judge = ("三臂的平均 MRER 均低于无增强，降幅 %.2f–%.2f（MRER 的 %.1f%%–%.1f%%）；"
                       "该矩阵为同一脚本重算，仅作横向比较，未对差做显著性检验。"
                       % (min(gaps), max(gaps), 100.0 * min(gaps) / none_m, 100.0 * max(gaps) / none_m))
    elif better:
        others = [a for a in ["randaug", "fact", "mixstyle"] if a not in better]
        c_judge = ("低于无增强的是 %s，%s 不低于无增强；该矩阵为同一脚本重算，仅作横向比较，未对差做显著性检验。"
                   % ("、".join(SHORT8[a] for a in better), "、".join(SHORT8[a] for a in others)))
    else:
        c_judge = "三臂的平均 MRER 都不低于无增强，强正则化在 clean 与 corruption 上都没有给出正向收益；该矩阵为同一脚本重算，仅作横向比较，未对差做显著性检验。"
    c_text = ("9 种 corruption 下，平均 MRER：%s；%s。%s"
              % (mrer_txt, worst_txt, c_judge))

any_win = any(A7[a]["vs_single"]["ci95"][0] > 0 for a in ARMS7) or any(
    A8[a]["vs_none"]["ci95"][0] > 0 for a in CMP8)
tail_sentence = ("综上，P7 与 P8 均未给出超过单任务基线的确认增益；主配置维持 P6，test 不重评，"
                 "结论边界不变。" if not any_win else
                 "综上，P7/P8 中存在统计显著的正向臂，但增益需按 15.1 验收线（0.5 个百分点）判断是否实质；"
                 "正式主配置与 test 一次性评估仍冻结，后续若采用需新的独立评估。")

print("P7:", p7_text)
print("P8:", p8_text)
print("CORR:", c_text)
print("TAIL:", tail_sentence)

# ================= PLAN =================
d = Document(PLAN_SRC)

# version + date
set_text(find_p(d, "v3.7 变更"), "v3.8 变更（相对 v3.7）：补做并回写多任务与强正则化消融（P7/P8，见 16.6），"
                                "16.1 状态表补两行；其余范围、协议与结论边界与 v3.7 相同。")
t0 = d.tables[0]
cell_set(t0.rows[0].cells[1], "v3.8（单一方案；仅使用给定数据集；含执行结果与 P7/P8 消融回写）")
cell_set(t0.rows[1].cells[1], "2026 年 12 月 15 日")
set_text(find_p(d, "16  实际执行结果与偏差    正式基线"),
         "16  实际执行结果与偏差    正式基线、S1–S4、稳健性补测、消融补测、偏差清单")
p_intro16 = find_p(d, "本章回写本项目方案的实际执行结果")
set_text(p_intro16, p_intro16.text.replace("见 16.5。", "见 16.5；P7/P8 消融补测见 16.6。"))

# 16.1 status table: append two rows cloned from the last row
t_stat = find_table_by_header(d, "阶段", "产物", "关键数字", "状态")
tr = copy.deepcopy(t_stat.rows[-1]._tr)
t_stat._tbl.append(tr)
r = t_stat.rows[-1]
cell_set(r.cells[0], "P7 多任务消融")
cell_set(r.cells[1], "异常头 / ROI / 全量三臂（dev 5 折 rep0）")
cell_set(r.cells[2], "合并 OOF：abn %s、roi %s、full %s；单任务 %s；配对差见 16.6"
         % (f4(A7["abn"]["pooled_macro_auc"]), f4(A7["roi"]["pooled_macro_auc"]),
            f4(A7["full"]["pooled_macro_auc"]), f4(A7["single"]["pooled_macro_auc"])))
cell_set(r.cells[3], "完成")
tr2 = copy.deepcopy(t_stat.rows[-1]._tr)
t_stat._tbl.append(tr2)
r = t_stat.rows[-1]
cell_set(r.cells[0], "P8 强正则化消融")
cell_set(r.cells[1], "RandAugment / FACT / MixStyle 三臂（dev 5 折 rep0）")
cell_set(r.cells[2], "合并 OOF：randaug %s、fact %s、mixstyle %s；无增强 %s%s"
         % (f4(A8["randaug"]["pooled_macro_auc"]), f4(A8["fact"]["pooled_macro_auc"]),
            f4(A8["mixstyle"]["pooled_macro_auc"]), f4(A8["none"]["pooled_macro_auc"]),
            ("；平均 MRER %s" % "、".join("%.2f" % C8[a]["summary"]["mean_mrer"] for a in ARMS8)) if C8 else ""))
cell_set(r.cells[3], "完成")

# 16.2 deviation bullet (after the S4 bullet)
s4 = find_p(d, "S4 的 lung_limited")
set_text(find_p(d, "16.2  与方案的三处偏差"), "16.2  与方案的主要偏差")
div = clone_para(s4, "P7/P8 消融的实现偏差：P7 的分割头只用 denseblock2/denseblock3 两级特征"
                     "（未实现多级 U-Net），损失权重取固定值（cls 1.0、异常头 0.3、一致性 0.05、分割 0.1）"
                     "而非不确定性加权；ROI 裁剪使用官方掩膜 bbox（3% padding），仅覆盖 1,898 行（78.1%），"
                     "无掩膜行按普通缩放。P8 选择 3 种增强而非「四选二」（RandAugment num_ops=2、magnitude=7；"
                     "FACT 为幅度插值简化版 β=0.1、无 co-teacher；MixStyle 作用于 denseblock2、p=0.3）；"
                     "corruption 矩阵按 16.3 的 9 条件在 dev OOF 上各臂重算，MRER 定义不变。")
s4._p.addnext(div._p)

# 16.6 inserted after the 16.5 conclusion paragraph, before appendix A
cursor = find_p(d, "四项里三项是负结果")._p
T_HEAD = find_p(d, "16.5  追加实验")
T_BODY = find_p(d, "主线（P0–P12）完成后")
T_CAP = find_p(d, "表 16-1")
T_TBL = find_table_by_header(d, "编号", "内容", "关键数字", "状态")

heading = "16.6  消融补充实验（P7/P8）"
intro = ("在 16.1 的正式基线（P6 rep0）之上补做两组 dev 消融，协议与 16.5 相同：DenseNet121（ImageNet）、"
         "160×160、ImageNet 标准化、10 轮、AdamW 1e-4、标签平滑 0.05、无早停；单任务基线复用 P6 rep0 OOF，"
         "配对差按簇 bootstrap。test 与 calib 未触碰。P7 三臂（异常头 / ROI / 全量）对应 13.2 第 3 项，"
         "P8 三臂（RandAugment / FACT / MixStyle）对应第 4 项；实现细节的偏差见 16.2。")

rows7 = [["配置", "合并 OOF macro-AUC", "折均值 ± 标准差", "相对单任务 ΔAUC [95% CI]（p）"]]
for arm in ["single"] + ARMS7:
    a = A7[arm]
    rows7.append([LBL7[arm], f4(a["pooled_macro_auc"]),
                  "%.4f ± %.4f" % (a["fold_macro_auc_mean"], a["fold_macro_auc_std"]),
                  "—" if arm == "single" else dsig(a["vs_single"])])

rows8 = [["配置", "合并 OOF macro-AUC", "折均值 ± 标准差", "相对无增强 ΔAUC [95% CI]（p）"]]
for arm in ARMS8:
    a = A8[arm]
    rows8.append([LBL8[arm], f4(a["pooled_macro_auc"]),
                  "%.4f ± %.4f" % (a["fold_macro_auc_mean"], a["fold_macro_auc_std"]),
                  "—" if arm == "none" else dsig(a["vs_none"])])

elements = [
    ("p", clone_para(T_HEAD, heading)),
    ("p", clone_para(T_BODY, intro)),
    ("p", clone_para(T_CAP, "表 16-2  多任务消融（P7，dev 2,431，rep0，5 折 OOF）")),
    ("t", clone_table(T_TBL, rows7)),
    ("p", clone_para(T_BODY, p7_text)),
    ("p", clone_para(T_CAP, "表 16-3  强正则化消融（P8，dev 2,431，rep0，5 折 OOF）")),
    ("t", clone_table(T_TBL, rows8)),
    ("p", clone_para(T_BODY, p8_text)),
]
if C8 is not None:
    rows_c = [["配置", "clean accuracy", "最差 accuracy（条件）", "平均 MRER"]]
    for arm in ARMS8:
        c = C8[arm]
        w = min(VARIANTS, key=lambda v: c[v]["accuracy"])
        rows_c.append([LBL8[arm], "%.4f" % c["summary"]["clean_accuracy"],
                       "%.4f（%s）" % (c[w]["accuracy"], w), "%.2f" % c["summary"]["mean_mrer"]])
    elements += [
        ("p", clone_para(T_CAP, "表 16-4  P8 各臂的 clean 与 corruption 准确率（dev OOF）")),
        ("t", clone_table(T_TBL, rows_c)),
        ("p", clone_para(T_BODY, c_text)),
    ]
elements.append(("p", clone_para(T_BODY, tail_sentence)))

for kind, obj in elements:
    el = obj._p if kind == "p" else obj._tbl
    cursor.addnext(el)
    cursor = el

d.save(PLAN_OUT)

# ================= REPORT =================
r = Document(REP_SRC)
# subtitle / meta table
sub = find_p(r, "数据审计 · 冻结基线")
set_text(sub, sub.text.replace("· v1.3", "· v1.4"))
p9 = find_p(r, "前八节对应 P0–P12 主线")
set_text(p9, p9.text.replace("本节补四项附加实验", "本节补四项附加实验（P7/P8 消融补测见 §6.4）"))
rt0 = r.tables[0]
cell_set(rt0.rows[1].cells[1], "v1.4（结题；含 P7/P8 消融）")
cell_set(rt0.rows[5].cells[1], "2026-12-15")

# abstract bullet after the v1.2 bullet
last_bullet = find_p(r, "第 5–6 周（v1.2）")
abs_txt = ("消融补充（v1.4）：P7 三臂（异常头 / ROI / 全量）与 P8 三臂（RandAugment / FACT / MixStyle）"
           "与单任务基线的差异均未达到统计显著，消融不改变主线配置与结论边界（§6.4）。" if not any_win else
           "消融补充（v1.4）：P7/P8 中存在统计显著的正向臂，需按 15.1 验收线判断是否实质；"
           "正式主配置与 test 一次性评估不变（§6.4）。")
abs_p = clone_para(last_bullet, abs_txt)
last_bullet._p.addnext(abs_p._p)

# 6.4 before section 7
sec7 = find_p(r, "7  结论与限度")
T_H = find_p(r, "6.3  数字口径说明")
T_B = find_p(r, "早期 CAM 报告的删除曲线")
T_C = find_p(r, "表 11  自监督")
T_T = r.tables[3]  # 5 x 4

intro_r = ("补做于 v1.4，用于补齐 13.2 的两项消融：P7 检验多任务结构先验（异常二分类粗头、ROI 裁剪、全量），"
           "P8 检验强正则化（RandAugment、FACT、MixStyle）。协议沿用正式基线（dev 2,431 张、rep0 五折、10 轮、"
           "ImageNet 标准化、无早停），单任务基线复用 P6 rep0 OOF，配对差按簇 bootstrap；test 与 calib 未触碰。")
el4 = [
    ("p", clone_para(T_H, "6.4  多任务与强正则化消融（P7/P8）")),
    ("p", clone_para(T_B, intro_r)),
    ("p", clone_para(T_C, "表 15  多任务消融（P7，dev OOF，与单任务配对）")),
    ("t", clone_table(T_T, rows7)),
    ("p", clone_para(T_B, p7_text)),
    ("p", clone_para(T_C, "表 16  强正则化消融（P8，dev OOF，与无增强配对）")),
    ("t", clone_table(T_T, rows8)),
    ("p", clone_para(T_B, p8_text)),
]
if C8 is not None:
    rows_cr = [["配置", "clean accuracy", "最差 accuracy（条件）", "平均 MRER"]]
    for arm in ARMS8:
        c = C8[arm]
        w = min(VARIANTS, key=lambda v: c[v]["accuracy"])
        rows_cr.append([LBL8[arm], "%.4f" % c["summary"]["clean_accuracy"],
                        "%.4f（%s）" % (c[w]["accuracy"], w), "%.2f" % c["summary"]["mean_mrer"]])
    el4 += [
        ("p", clone_para(T_C, "表 17  P8 各臂的 clean 与 corruption 准确率（dev OOF）")),
        ("t", clone_table(T_T, rows_cr)),
        ("p", clone_para(T_B, c_text)),
    ]
el4.append(("p", clone_para(T_B, tail_sentence)))

# insert all just before section 7 heading: use anchor = previous element (6.3 paragraph)
anchor = find_p(r, "早期 CAM 报告的删除曲线")._p
for kind, obj in el4:
    el = obj._p if kind == "p" else obj._tbl
    anchor.addnext(el)
    anchor = el

# conclusions table: add row
t8 = None
for tb in r.tables:
    if tb.rows[0].cells[0].text.strip() == "结论":
        t8 = tb
        break
assert t8 is not None
tr = copy.deepcopy(t8.rows[-1]._tr)
t8._tbl.append(tr)
rr = t8.rows[-1]
cell_set(rr.cells[0], "P7/P8 出现统计显著正向臂，需按验收线判断；test 与主配置仍冻结" if any_win
         else "P7/P8 各臂相对基线差异均未达统计显著，不改变交付配置")
cell_set(rr.cells[1], "中")

# 未决项 update
uv = find_p(r, "未决项：")
set_text(uv, "未决项：外部独立队列验证（阻塞，无数据）；端到端服务化与前端（只写了部署规则，未实现）。"
             "来源链接低 margin 的敏感性已做，剔除后 AUC 变化 ≤ 0.0001；P7/P8 消融已补做（§6.4）。")

# deliverables: new bullet after 追加实验 bullet
ab = find_p(r, "追加实验：ssl_contrast.py")
nb = clone_para(ab, "消融补充（v1.4）：p7_multitask.py / p8_regularization.py；结果在 experiments/p7、"
                    "experiments/p8（含 corruption.json、oof_*.csv 与各折权重）")
ab._p.addnext(nb._p)

# deliverables table: plan version
t13 = r.tables[len(r.tables) - 1]
for row in t13.rows:
    for c in row.cells:
        if "进阶技术方案_v3.4" in c.text:
            cell_set(c, c.text.replace("v3.4", "v3.8"))

r.save(REP_OUT)
print("saved", PLAN_OUT)
print("saved", REP_OUT)
