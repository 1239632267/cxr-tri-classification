# -*- coding: utf-8 -*-
"""Build the source-heterogeneity special report (docx) from experiment JSONs."""
import csv
import json
import os

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from cxr_config import WS
CX = WS + r"\cxr-tri"
MAN = CX + r"\manifests"
EXP = CX + r"\experiments"
OUT = WS + r"\胸部X线三分类_来源异质性专项报告_v1.1.docx"

NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2E, 0x74, 0xB5)
GRAY = RGBColor(0x59, 0x59, 0x59)
BODY = "等线"
HEI = "微软雅黑"


def feat(run, size=10.5, bold=False, color=None, font=BODY):
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.name = font
    run._element.rPr.rFonts.set(qn("w:eastAsia"), font)
    if color is not None:
        run.font.color.rgb = color


def para(doc, text="", size=10.5, bold=False, color=None, align=None, space_after=6,
         line=1.45, indent=None, font=BODY):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(space_after)
    pf.line_spacing = line
    if indent is not None:
        pf.left_indent = Cm(indent)
    if align:
        p.alignment = align
    if text:
        feat(p.add_run(text), size, bold, color, font)
    return p


def h1(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    feat(p.add_run(text), 15, True, NAVY, HEI)
    pPr = p._p.get_or_add_pPr()
    ol = OxmlElement("w:outlineLvl"); ol.set(qn("w:val"), "0"); pPr.append(ol)
    return p


def h2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    feat(p.add_run(text), 11.5, True, BLUE, HEI)
    pPr = p._p.get_or_add_pPr()
    ol = OxmlElement("w:outlineLvl"); ol.set(qn("w:val"), "1"); pPr.append(ol)
    return p


def bullet(doc, text, size=10.5):
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.4
    feat(p.add_run(text), size)
    return p


def shade(cell, hexcolor):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:color"), "auto"); sh.set(qn("w:fill"), hexcolor)
    tcPr.append(sh)


def table(doc, header, rows, widths, header_bg="1F3864", size=9):
    total_w = sum(widths)
    if total_w > 16.2:
        widths = [w * 16.2 / total_w for w in widths]
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for i, h in enumerate(header):
        c = t.rows[0].cells[i]
        c.width = Cm(widths[i])
        c.text = ""
        p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        feat(p.add_run(h), size, True, RGBColor(0xFF, 0xFF, 0xFF))
        shade(c, header_bg)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].width = Cm(widths[i])
            cells[i].text = ""
            p = cells[i].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if i else WD_ALIGN_PARAGRAPH.LEFT
            feat(p.add_run(str(v)), size)
    return t


def load(name):
    p = os.path.join(EXP, name + ".json")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def main():
    full, border, lung = load("arm_full"), load("arm_border"), load("arm_lung")
    xfer, src = load("xfer"), load("src_cls")

    link = list(csv.DictReader(open(os.path.join(MAN, "orig_link.csv"), encoding="utf-8")))
    total = {"Normal": 1250, "Lung_Opacity": 1125, "Viral Pneumonia": 1100}
    matched = {}
    for r in link:
        matched[r["class"]] = matched.get(r["class"], 0) + 1

    # source x class
    src_tab = {}
    for r in link:
        u = r["url"]
        s = ("sirm.org (Italy)" if "sirm" in u else
             "RSNA Pneumonia Challenge" if "rsna-pneumonia" in u else
             "Kaggle chest-xray-pneumonia" if "chest-xray-pneumonia" in u else "(no url)")
        src_tab.setdefault(s, {}).setdefault(r["class"], 0)
        src_tab[s][r["class"]] += 1
    src_order = ["RSNA Pneumonia Challenge", "Kaggle chest-xray-pneumonia", "sirm.org (Italy)", "(no url)"]
    src_order = [s for s in src_order if s in src_tab]

    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.3)
    sec.top_margin = Cm(2.2); sec.bottom_margin = Cm(2.0)

    # cover
    para(doc, "胸片三分类数据", 12, True, BLUE, WD_ALIGN_PARAGRAPH.CENTER, 4, font=HEI)
    p = para(doc, "来源异质性专项报告", 26, True, NAVY, WD_ALIGN_PARAGRAPH.CENTER, 6, font=HEI)
    para(doc, "Lung X-Ray Image（Normal / Lung_Opacity / Viral Pneumonia）· 3,475 张", 11,
         False, GRAY, WD_ALIGN_PARAGRAPH.CENTER, 18)
    para(doc, "版本 v1.0　·　2026-12-09　·　对应项目决策：暂停 P7，先完成本专项", 10,
         False, GRAY, WD_ALIGN_PARAGRAPH.CENTER, 10)
    para(doc, "本报告回答三个问题：当前 0.98 的高分是否被来源/伪影解释；按来源拆分后还剩多少性能；"
              "现有数据能否把「疾病效应」与「来源效应」分开。结论按「支持/削弱/无法判断」书写，不写成「已证明」。",
         10, False, None, WD_ALIGN_PARAGRAPH.LEFT, 6, 1.5)

    # 0 summary
    h1(doc, "0　摘要")
    bullet(doc, "同协议、同骨干、同折的四个对照臂：完整图 macro-AUC 0.9859，仅边缘环 0.9502，仅肺野（真实掩膜）0.9809；"
                "跨库迁移（异常 vs 正常）只有 0.710 / 0.754。")
    bullet(doc, "仅肺野仍保 0.98 → 肺内确有可分疾病信号；仅边缘环 0.95 → 同时存在强类相关非肺信号（裁剪、留白、标注、风格）。")
    bullet(doc, "跨库 AUC 掉约 0.23–0.28，说明 0.98 是「内部同分布」成绩，不能直接外推为临床泛化能力。")
    bullet(doc, "在 Normal 内部区分两个来源（RSNA vs Kaggle-CXR）的 AUC 仅 0.555 ≈ 随机，说明「边缘高分」不是可学习的库级指纹，"
                "更像类相关的版面/留白/标注差异 —— 但该检验样本小、只训 3 epoch，结论要留余地。")
    bullet(doc, "来源与类别高度绑定：Lung_Opacity 全部来自 RSNA，Viral 全部来自 Kaggle-CXR，Normal 跨两库；"
                "留一来源验证在结构上不可行，本报告改用「跨库异常/正常迁移」与「同类别内来源判别」两个可执行替代。")

    table(doc, ["臂", "输入", "macro-AUC（均值 ± std）", "95% CI", "macro-F1", "一句话结论"], [
        ["A 完整图", "299→160 全图", f"{full['macro_auc_mean']:.4f} ± {full['macro_auc_std']:.4f}",
         f"[{full['macro_auc_ci95'][0]:.4f}, {full['macro_auc_ci95'][1]:.4f}]", f"{full['macro_f1_mean']:.4f}", "内部基线"],
        ["B 仅边缘环", "外圈 20px（原图尺度）", f"{border['macro_auc_mean']:.4f} ± {border['macro_auc_std']:.4f}",
         f"[{border['macro_auc_ci95'][0]:.4f}, {border['macro_auc_ci95'][1]:.4f}]", f"{border['macro_f1_mean']:.4f}", "强非肺信号"],
        ["C 仅肺野", "真实肺掩膜内", f"{lung['macro_auc_mean']:.4f} ± {lung['macro_auc_std']:.4f}",
         f"[{lung['macro_auc_ci95'][0]:.4f}, {lung['macro_auc_ci95'][1]:.4f}]", f"{lung['macro_f1_mean']:.4f}", "肺内信号真实"],
        ["D 跨库迁移", "RSNA 训练 → Kaggle 测试", "0.7104（二分类异常/正常）", "—", "—", "掉 0.23+"],
        ["D 跨库迁移", "Kaggle 训练 → RSNA 测试", "0.7539（二分类异常/正常）", "—", "—", "掉 0.21+"],
    ], [2.4, 4.0, 3.6, 2.6, 1.9, 2.9], size=8.5)
    para(doc, "注：A–C 为 dev 集 5 折（3 epoch、DenseNet121、160px）；D 为二分类「异常 vs 正常」，训练/测试分别只用单库图像，"
              "测试集为另一库的「正常 + 该库异常类」子集。", 8.5, False, GRAY, None, 8)

    # 1 questions
    h1(doc, "1　问题与范围")
    para(doc, "项目在 P6 得到 dev 5 折 macro-AUC ≈ 0.986 后暂停 P7（多任务）。暂停理由不是分数低，而是分数无法归因："
              "若类间差异主要由来源、刻度、留白、标注等非肺信息贡献，继续加异常头/分割头只会把问题埋得更深。")
    para(doc, "本专项要回答三个问题：", 10.5, True)
    bullet(doc, "Q1：去掉肺外区域后，性能还剩多少？——检验「只看边缘」能否复现高分。")
    bullet(doc, "Q2：只保留肺野后，性能还剩多少？——检验肺内是否真有可分信号。")
    bullet(doc, "Q3：换一个来源库，性能还剩多少？——检验内部高分能否外推。")
    para(doc, "范围：仅使用 dev 划分（2,432 张）与已冻结的测试集（521 张，全程未参与）。不训练正式基线，不做超参搜索，"
              "不进入 P7；所有数字都是「同协议对照」，用于归因，不作为最终交付指标。", 10.5, False, GRAY)

    # 2 method
    h1(doc, "2　数据与来源回溯方法")
    h2(doc, "2.1　为什么必须回溯原始库")
    para(doc, "本地 3,475 张 299×299 JPEG 无文件名线索、无患者 ID、无来源字段，全部文件的 JPEG 量化表签名完全一致，"
              "说明它们经过同一条重编码管线，法证指纹无法区分来源。唯一可行的办法是回到原始发布库，用感知哈希把本地文件与原始 PNG 对上，"
              "再取原始文件名、metadata.xlsx 的来源 URL 与官方肺掩膜。")
    h2(doc, "2.2　匹配流程与阈值")
    para(doc, "原始库：COVID-19 Radiography Database 镜像（HuggingFace umairinayat/fyp-dataset，covid19_radiography.zip，"
              "21,165 张 PNG + 21,165 张掩膜 + 4 个 metadata.xlsx）。流程：")
    bullet(doc, "① 32×32 DCT 感知哈希（64 bit）做候选；② 类内限制（Normal 只对 Normal，避免跨类错配）；"
                "③ 对候选前 3 名做 64×64 相关系数复核；④ 汉明 ≤ 8 且相关 ≥ 0.80 记为匹配。")
    bullet(doc, "匹配结果 2,952 / 3,475（85.0%）；未匹配 523 张保留在数据中，来源标为 unknown，不参与来源拆分统计，"
                "但在完整图/肺野臂中照常使用（其掩膜缺失，见 2.4）。")
    table(doc, ["类别", "本地张数", "匹配成功", "覆盖率", "匹配中掩膜可用"], [
        [c, total[c], matched.get(c, 0), f"{100*matched.get(c,0)/total[c]:.1f}%", matched.get(c, 0)]
        for c in ["Normal", "Lung_Opacity", "Viral Pneumonia"]
    ], [3.6, 2.8, 3.0, 2.6, 3.4])
    para(doc, "表 1　匹配覆盖（本地 → COVID-19 Radiography Database）", 8.5, False, GRAY, WD_ALIGN_PARAGRAPH.CENTER)

    h2(doc, "2.3　来源 × 类别")
    rows = []
    for s in src_order:
        d = src_tab[s]
        rows.append([s] + [d.get(c, 0) for c in ["Normal", "Lung_Opacity", "Viral Pneumonia"]] + [sum(d.values())])
    rows.append(["合计"] + [sum(src_tab[s].get(c, 0) for s in src_order) for c in
                          ["Normal", "Lung_Opacity", "Viral Pneumonia"]] +
                [sum(sum(src_tab[s].values()) for s in src_order)])
    table(doc, ["来源", "Normal", "Lung_Opacity", "Viral Pneumonia", "合计"], rows, [6.4, 2.9, 3.4, 3.6, 2.2])
    para(doc, "表 2　来源 × 类别（仅匹配上的 2,952 张）", 8.5, False, GRAY, WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "这张表就是本专项最重要的事实：Lung_Opacity 100% 来自 RSNA，Viral 100% 来自 Kaggle-CXR，Normal 跨两库。"
              "只要模型能认出「这是 RSNA 风格 / 这是 Kaggle 风格」，就能在不知道病灶的情况下得到很高的三分类准确率。"
              "因此任何「内部高分」都必须先过来源检验。", 10.5)

    h2(doc, "2.4　掩膜与肺野臂")
    para(doc, "匹配上的 2,952 张中，2,071 张落在 dev（占 dev 2,432 张的 85.2%），用官方掩膜把肺外区域置零，"
              "得到 C 臂（仅肺野）。B 臂用外圈 20px（按原图 299 尺度）环带、中心置零。A 臂为全图。三臂共用同一划分、同一骨干、"
              "同一优化器与 epoch 数，只改输入。")

    # 3 results
    h1(doc, "3　四组对照结果")
    h2(doc, "3.1　协议")
    para(doc, "dev 2,432 张（5 折，来自 3 次重复划分的第 0 次，按 md5 簇分组、按类分层）；DenseNet121（ImageNet 预训练）；"
              "160×160；AdamW（lr 1e-4、wd 1e-4）；batch 64；3 epoch；单卡 RTX 4060 Laptop。指标：macro-AUC（OvR，逐类连续概率），"
              "bootstrap 500 次 95% CI；macro-F1 用 argmax。测试集全程未参与。")
    para(doc, "划分保持不变：dev/calib/test = 70/15/15、按 md5 簇分组、按类分层，测试集 521 张仍封存。"
              "本专项没有重划分，原因有二：一是来源信息与类别 1:1 绑定，无法据此构造「来源平衡」的新划分；"
              "二是重划分会让此前的基线与冻结快照失去可比性。所有对照都在 frozen_v1 划分上复跑。", 10.5)
    h2(doc, "3.2　主结果")
    table(doc, ["对照", "所答问题", "结果", "解读"], [
        ["A 完整图", "内部上限", f"macro-AUC {full['macro_auc_mean']:.4f}", "与 P6 一致，确认基线可复现"],
        ["B 仅边缘环", "Q1 肺外够不够", f"macro-AUC {border['macro_auc_mean']:.4f}", "只靠边缘仍有 0.95，肺外信号很强"],
        ["C 仅肺野", "Q2 肺内有没有", f"macro-AUC {lung['macro_auc_mean']:.4f}", "肺内确有可分信号，接近全图"],
        ["D 跨库且跨异常类型（RSNA→Kaggle）", "Q3 能不能外推", "AUC 0.7104", "换库同时换了异常定义，落差不能全归因于风格"],
        ["D 跨库且跨异常类型（Kaggle→RSNA）", "Q3 能不能外推", "AUC 0.7539", "同上，只能读作联合哨兵"],
        ["E 同类别来源判别", "来源是否可学", f"AUC {src['source_auc_mean']:.4f}", "Normal 内部分不出两库 ≈ 随机"],
    ], [3.8, 3.6, 4.4, 5.2], size=8.5)
    para(doc, "表 3　四组对照（A–C 为 5 折均值；D 为单次跨库迁移；E 为 Normal 内部 5 折来源判别）", 8.5, False, GRAY,
         WD_ALIGN_PARAGRAPH.CENTER)

    h2(doc, "3.3　逐折数字")
    for name, d in (("A 完整图", full), ("B 仅边缘环", border), ("C 仅肺野", lung)):
        folds = [f"{x['macro_auc']:.4f}" for x in d["per_fold"]]
        para(doc, f"{name}：fold0–4 = " + " / ".join(folds) + f"；均值 {d['macro_auc_mean']:.4f}，std {d['macro_auc_std']:.4f}。", 10)

    # 4 interpretation
    h1(doc, "4　解读：支持、削弱与无法判断")
    para(doc, "（1）支持「肺内确有疾病信号」的证据：C 臂把肺外全部置零后仍达 0.9809，且三类召回均衡（Normal 0.88–0.94、"
              "Opacity 0.84–0.86、Viral 0.94–0.96）。这说明 0.98 不是纯粹由边框/文字撑起来的。", 10.5)
    para(doc, "（2）支持「存在强类相关非肺信号」的证据：B 臂只保留 20px 环带就有 0.9502，且 Viral 在 B 臂上召回高达 0.97–0.99，"
              "远高于其肺野信息应有的水平；这与「Viral 全部来自 Kaggle-CXR、其留白/裁剪/标注风格与 RSNA 不同」一致。", 10.5)
    para(doc, "（3）削弱「0.98 等于临床能力」的证据：跨库迁移只有 0.71–0.75。但必须写明该实验同时更换了「来源」与「异常定义」"
              "（RSNA 侧为 Lung_Opacity、Kaggle 侧为 Viral Pneumonia），落差无法拆分为来源与疾病定义两部分；"
              "它只能读作「换库后明显下降」的联合哨兵，不能单独归因于成像风格。", 10.5)
    para(doc, "（4）无法判断的部分：E 臂（Normal 内部来源判别）只有 0.555，说明「库级指纹」并不能被一个小模型轻易学到，"
              "因此 B 臂的高分也可能来自类相关的版面差异（例如不同库的裁边、对比度、标注位置），而不是单一「来源标签」。"
              "本报告不能据此断言「模型只看边框」，只能断言「肺外信息足以单独完成分类，且跨库不稳定」。", 10.5)
    para(doc, "（5）结构性限制：Lung_Opacity 只来自 RSNA、Viral 只来自 Kaggle-CXR，留一来源验证无法同时保留三类；"
              "任何「按来源验证」都只能退化为二分类或单类比较。这一点必须写进项目结论，而不是用更多多任务技巧掩盖。", 10.5)

    # 5 decision
    h1(doc, "5　结论与决策建议")
    table(doc, ["判断", "依据", "下一步"], [
        ["不能把 0.98 当作泛化能力", "跨库 0.71–0.75；边缘臂 0.95", "报告与对外表述统一改为「内部同分布成绩」"],
        ["可以继续做方法，但必须先加约束", "肺野臂 0.98，说明信号真实", "P7 前先落地：肺野输入或肺野一致性正则、来源分层评估"],
        ["不补外部数据（项目方数据边界）", "类别与来源 1:1 绑定；只允许使用给定 3,475 张", "把结论限定为内部同分布 + 来源分层；跨库二分类迁移作为内部分布外哨兵"],
        ["留一来源验证不可行", "类别-来源绑定", "改用跨库二分类迁移 + 同类别来源判别 + 肺野/边缘分解三件套"],
    ], [5.2, 5.6, 6.2], size=8.5)
    para(doc, "表 4　决策建议", 8.5, False, GRAY, WD_ALIGN_PARAGRAPH.CENTER)
    para(doc, "据此建议：按项目方数据边界，不引入任何外部数据；先做两件低成本、高收益的事 ——（a）把「肺野掩膜输入 + 肺外遮挡增强」加入训练协议，"
              "并在验收中同时报告「全图 / 仅肺野 / 仅边缘」三组数字；（b）在评估协议中固定加入一个「跨库二分类迁移」检查，用给定数据内部的两个来源子集互为训练/测试，作为内部分布外哨兵。"
              "完成这两项后，P7 的消融才有意义；对外表述一律限定为「内部同分布 + 来源分层」，不得写成外部泛化。", 10.5)

    # 6 limits
    h1(doc, "6　局限")
    bullet(doc, "匹配覆盖 85%，523 张未匹配（多为重编码后感知哈希漂移），其来源未知；来源表只描述匹配子集。")
    bullet(doc, "原始库只有文件名与来源 URL，没有患者编号；任何「患者级」结论在本数据上都不可能成立，报告中一律用「图像」而非「患者」。")
    bullet(doc, "四臂均为 3 epoch 的短训练，绝对值低于正式基线；结论只用于同协议相对比较，不用于验收。")
    bullet(doc, "跨库迁移是二分类（异常/正常），与三分类任务不同尺度，不能与 0.98 直接相减。")
    bullet(doc, "Normal 内部来源判别中 Kaggle-CXR 子集仅约 135 张（dev），样本小、方差大，0.555 只能读作「未发现可学指纹」。")

    # 7 remediation
    h1(doc, "7　复核修订（frozen_v2，2026-12-09）")
    RES = os.path.join(CX, "experiments", "frozen_v2_results")
    with open(os.path.join(RES, "same_sample_summary.json"), encoding="utf-8") as f:
        sres = json.load(f)
    with open(os.path.join(RES, "run_meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    para(doc, "审计指出第 3 节 A/B/C 的样本数不一致（全图 2,432 vs 肺野 2,071）、来源回溯存在一对多、近重复跨集合。"
              "已按审计意见重建 frozen_v2（一对多按相关系数保留、md5/同源/同类 pHash≤4 绑定重划，跨集合违规复核为 0），"
              "并在同一批图像上重跑四臂。本节数字取代第 3 节 A/B/C 的旧协议结果；旧数字保留作为 frozen_v1 审计历史。", 9)
    label = {"full": "A 完整图", "border": "B 仅边缘环", "lung": "C 仅肺野", "maskonly": "F 仅二值掩膜"}
    rows = []
    for a in ["full", "border", "lung", "maskonly"]:
        d = sres[a]
        rows.append([label[a], f"{d['macro_auc_mean']:.4f} ± {d['macro_auc_std']:.4f}",
                     f"[{d['macro_auc_ci95'][0]:.4f}, {d['macro_auc_ci95'][1]:.4f}]", f"{d['macro_f1_mean']:.4f}"])
    table(doc, ["对照（同样本）", "macro-AUC", "95% CI", "macro-F1"], rows, [6.0, 4.6, 5.0, 3.0], size=8.5)
    para(doc, f"n={meta['n']}（三类 {meta['classes'][0]}/{meta['classes'][1]}/{meta['classes'][2]}），同一 5 折、同一种子基数 {meta['seed_base']}、"
              "同一 3 epoch 与优化器，只改输入像素。", 9, False, GRAY)
    occl = sres.get("occlusion", {})
    if occl:
        orows = [["原图", f"{occl['original']['macro_auc']:.4f}"],
                 ["去边缘", f"{occl['edge_zeroed']['macro_auc']:.4f}"],
                 ["肺野限定", f"{occl['lung_limited']['macro_auc']:.4f}"]]
        table(doc, ["同一 full 权重 × 输入", "macro-AUC"], orows, [10.0, 6.0], size=8.5)
        para(doc, "遮挡评估用同一组权重、同一批验证图像，回答「原模型依赖什么」，与四臂重训互为补充。", 9, False, GRAY)

    # 8 reproduce
    h1(doc, "8　复现与产物")
    table(doc, ["产物", "路径"], [
        ["本地→原始库链接", r"cxr-tri\manifests\orig_link.csv"],
        ["来源 × 类别表", r"cxr-tri\manifests\source_table.csv"],
        ["来源清单（全量）", r"cxr-tri\manifests\source_manifest.csv"],
        ["四臂结果", r"cxr-tri\experiments\arm_full.json / arm_border.json / arm_lung.json"],
        ["跨库迁移", r"cxr-tri\experiments\xfer.json"],
        ["来源判别", r"cxr-tri\experiments\src_cls.json"],
        ["脚本", r"cxr-tri\match_source3.py / build_lung_cache.py / arms.py / xfer.py / src_cls.py"],
        ["冻结快照", "cxr-tri\\experiments\\frozen_v1\\"],
    ], [4.6, 11.4], size=8.5)
    para(doc, "运行环境：Python 3.12（bundled），torch 2.5.1+cu121（直接解包 wheel 到 .venv-cu），torchvision 0.20.1+cu121；"
              "数据与缓存均在本机，未上传。", 9, False, GRAY)

    doc.save(OUT)
    print("saved", OUT, os.path.getsize(OUT))


if __name__ == "__main__":
    main()