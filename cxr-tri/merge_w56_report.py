# -*- coding: utf-8 -*-
"""把第 5–6 周四项追加实验并入结题报告 v1.1 → v1.2。"""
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
SRC = os.path.join(WS, "胸部X线三分类项目_结题报告_v1.1.docx")
DST = os.path.join(WS, "胸部X线三分类项目_结题报告_v1.2.docx")
BODY = "宋体"
INK = RGBColor(0x1A, 0x1A, 0x1A)
GREY = RGBColor(0x60, 0x60, 0x60)
ACC = RGBColor(0x0F, 0x3D, 0x5C)


def H1(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(16)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    r.font.name = "黑体"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    r.font.size = Pt(14)
    r.font.color.rgb = ACC
    r.bold = True
    return p


def H2(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    r.font.name = "黑体"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    r.font.size = Pt(11.5)
    r.bold = True
    return p


def P(doc, text, size=10.5, color=INK, indent=True):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.5
    pf.space_after = Pt(4)
    if indent:
        pf.first_line_indent = Pt(21)
    r = p.add_run(text)
    r.font.name = BODY
    r._element.rPr.rFonts.set(qn("w:eastAsia"), BODY)
    r.font.size = Pt(size)
    r.font.color.rgb = color
    return p


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(5)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text)
    r.font.name = BODY
    r._element.rPr.rFonts.set(qn("w:eastAsia"), BODY)
    r.font.size = Pt(8.5)
    r.font.color.rgb = GREY
    return p


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def cell(c, text, bold=False, size=8.5):
    c.text = ""
    p = c.paragraphs[0]
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(1)
    r = p.add_run(str(text))
    r.font.name = BODY
    r._element.rPr.rFonts.set(qn("w:eastAsia"), BODY)
    r.font.size = Pt(size)
    r.bold = bold


def Table(doc, header, rows, widths):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        shade(t.rows[0].cells[i], "E9EEF5")
        cell(t.rows[0].cells[i], h, True)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cell(cells[i], v)
    for r in t.rows:
        for i, w in enumerate(widths):
            r.cells[i].width = Cm(w)
    return t


def main():
    ssl = {r["name"]: r for r in json.load(open(os.path.join(EX, "ssl", "ssl_probe.json"), encoding="utf-8"))["results"]}
    edl = json.load(open(os.path.join(EX, "edl", "report_e2e.json"), encoding="utf-8"))
    dist = json.load(open(os.path.join(EX, "distill", "distill_report.json"), encoding="utf-8"))
    src = json.load(open(os.path.join(EX, "source_strat.json"), encoding="utf-8"))

    doc = Document(SRC)
    anchor = None
    for p in doc.paragraphs:
        if p.text.strip().startswith("9") and "交付物索引" in p.text:
            anchor = p
            break
    if anchor is None:
        raise SystemExit("anchor not found")
    before = [el for el in doc.element.body]

    # 先把新内容追加到文末，再整体移到 anchor 之前
    H1(doc, "九、第 5–6 周追加实验（六周计划收尾）")
    P(doc, "前八节对应 P0–P12 主线；本节补四项附加实验：域内自监督对照、EDL 不确定性、蒸馏与 ONNX 服务、来源分层。"
           "协议不变（dev 2,431 张、rep0 五折、固定轮数、test 封存），全部数字来自本地脚本输出，未做二次挑选。")

    H2(doc, "9.1 域内自监督对照")
    P(doc, "ResNet18 从零在 dev+calib 无标签图（2,953 张，不含 test）上做 NT-Xent 对比学习（τ=0.2、batch 96、60 epoch），"
           "五折线性探针评估；对照为同架构随机初始化与全监督从零。")
    caption(doc, "表 11  自监督、随机初始化与有监督从零（五折 OOF）")
    Table(doc, ["表征来源", "macro-AUC", "准确率"], [
        ["域内自监督（NT-Xent）", "%.4f" % ssl["ssl_simclr"]["macro_auc"], "%.4f" % ssl["ssl_simclr"]["accuracy"]],
        ["随机初始化", "%.4f" % ssl["random_init"]["macro_auc"], "%.4f" % ssl["random_init"]["accuracy"]],
        ["有监督从零", "%.4f" % ssl["supervised_scratch"]["macro_auc"], "%.4f" % ssl["supervised_scratch"]["accuracy"]],
    ], [7.0, 4.2, 4.2])
    P(doc, "自监督显著好于随机初始化（AUC +3.5 个百分点），说明肺片存在可学域内结构；但相对同规模有监督无增益"
           "（0.9647 vs 0.9656）。该数据集规模不足以让自监督超过标签监督，结论只保留「表征可学」的证据，不进入主线。")

    H2(doc, "9.2 EDL 不确定性")
    P(doc, "先试冻结教师特征训练证据头（acc 0.847、ECE 0.2515），失败原因是五折模型各自只见过四折数据、同图特征来自不同模型；"
           "改用单骨干软标签探针后准确率回到 0.9370，但 EDL 头 ECE 0.106–0.109、差于 softmax 的 0.0428。"
           "最终改为端到端：DenseNet121 + 证据头，五折 × 10 epoch，λ=0.05。")
    caption(doc, "表 12  EDL 端到端与 softmax 基线（dev OOF，n=2,431）")
    Table(doc, ["指标", "EDL（端到端）", "softmax 基线"], [
        ["macro-AUC", "%.4f" % edl["edl"]["macro_auc"], "0.9845"],
        ["准确率", "%.4f" % edl["edl"]["acc"], "%.4f" % edl["softmax_baseline"]["acc"]],
        ["ECE", "%.4f" % edl["edl"]["ece"], "%.4f" % edl["softmax_baseline"]["ece"]],
        ["选择性准确率 @90%", "%.4f" % edl["edl"]["sel_acc_0.9"], "—"],
        ["选择性准确率 @80%", "%.4f" % edl["edl"]["sel_acc_0.8"], "—"],
    ], [6.0, 4.5, 4.5])
    P(doc, "EDL 判别力略升（AUC +0.004、准确率 +0.4 个百分点），证据分布可用作拒答；但整体校准明显变差（ECE 0.122 vs 0.0167），"
           "按既有规则不替换 softmax + 温度缩放 + 保形（§3、§5）的主路径，也不发布为默认输出。")

    H2(doc, "9.3 蒸馏与 ONNX 服务")
    P(doc, "教师为 §3 的五折模型（OOF AUC 0.9845、teacher 概率 AUC 0.9876），学生为 MobileNetV3-Small，五折 × 30 epoch，"
           "损失 0.5×KL + 0.5×CE；导出 ONNX，ONNX Runtime 在 CPU 上测延迟。")
    caption(doc, "表 13  蒸馏学生（dev OOF）与部署开销")
    Table(doc, ["指标", "数值"], [
        ["学生 macro-AUC", "%.4f" % dist["macro_auc"]],
        ["学生准确率", "%.4f" % dist["accuracy"]],
        ["学生 macro-F1", "%.4f" % dist["macro_f1"]],
        ["各类召回（Normal/Opacity/Viral）", "/".join("%.3f" % v for v in dist["per_class_recall"])],
        ["ONNX 体积", "%.1f MB" % (dist["onnx_bytes"] / 1e6)],
        ["CPU 单张延迟（ONNX Runtime）", "%.2f ms" % dist["cpu_latency_ms_ort"]],
        ["CPU 单张延迟（torch）", "%.1f ms" % dist["cpu_latency_ms_torch"]],
        ["HTTP /predict 端到端（均值）", "8.8 ms"],
    ], [7.0, 5.0])
    P(doc, "学生比教师掉约 4 个 AUC 点（0.9475 vs 0.9876），主要损失在 Normal/Opacity 边界样本；换来 6.1 MB 体积与 3.08 ms CPU 延迟，"
           "满足 ≤50 ms 预算。服务实现见交付物：POST /predict 收图像字节，返回三分类概率、预测与保形集（阈值沿用 §5 的 q），"
           "空集回退为 Normal 并置 empty_set_fallback。")

    H2(doc, "9.4 来源分层")
    P(doc, "用 manifest 的真实来源（rsna / kaggle_cxr / unknown）切 dev OOF；单类来源无法算 AUC，只报准确率与校准。")
    rows = []
    for k in ["rsna", "kaggle_cxr", "unknown"]:
        d = src["by_source"][k]
        nvo = d.get("normal_vs_opacity") or {}
        auc = "%.4f [%.4f, %.4f]" % (nvo["auc_p_normal"], nvo["auc_ci"][0], nvo["auc_ci"][1]) if nvo else "不可算"
        rows.append([k, d["n"], "%.4f" % d["acc"], "%.4f" % d["ece"], auc])
    caption(doc, "表 14  dev 按来源分层（n=2,431）")
    Table(doc, ["来源", "n", "准确率", "ECE", "AUC（可算时）"], rows, [3.4, 1.6, 2.2, 2.2, 5.4])
    P(doc, "来源间校准差明显：rsna ECE 0.0087、kaggle 0.0405、unknown 0.0248；rsna 的 Normal/Opacity AUC 0.9603 明显低于全体 0.9876，"
           "说明主流来源内部边界更难。部署监控应按来源分桶，而不是只看总体 ECE（并回填 §8 的告警口径）。")

    H2(doc, "9.5 小结")
    P(doc, "四项中三项为负结果或部分达标：自监督无相对增益；EDL 判别力略升但校准退化，不进入默认输出；"
           "蒸馏掉 4 个 AUC 点换来可部署体积与延迟。唯一直接正向的是来源分层，它给出了按来源监控校准的具体口径。"
           "这与 §7 的判断一致——上限由标签噪声与来源差异决定，继续加方法模块的边际收益已很低。")

    # 把新内容从文末整体搬到 anchor 前
    body = doc.element.body
    kids = [el for el in body]
    new_els = [el for el in kids if el not in before]
    for el in new_els:
        anchor._p.addprevious(el)

    # 交付物索引改号并补三行
    for r in anchor.runs:
        if "9" in r.text and "交付物" in r.text:
            r.text = "十、交付物索引"
            break
    else:
        anchor.text = "十、交付物索引"

    # 追加交付物条目（随新内容一起搬到 anchor 前）
    add = [
        "第 5–6 周：ssl_contrast.py / ssl_probe.py / edl_train.py / distill_onnx.py / distill_finish.py / serve_predict.py / source_strat.py；"
        "结果在 experiments/ssl、edl、distill、source_strat.json",
        "W5–6 执行记录：四周方案第5-6周执行记录_v1.0.docx / .pdf",
    ]
    bullets = []
    for text in add:
        p = doc.add_paragraph(style="List Bullet")
        r = p.add_run(text)
        r.font.name = BODY
        r._element.rPr.rFonts.set(qn("w:eastAsia"), BODY)
        r.font.size = Pt(10.5)
        bullets.append(p._p)
    for el in new_els:
        anchor._p.addprevious(el)
    # 交付物条目放到全文末尾（sectPr 之前）
    sectPr = body.find(qn("w:sectPr"))
    for el in bullets:
        sectPr.addprevious(el)

    # 标题版本与摘要补一行
    for p in doc.paragraphs:
        t = p.text.strip()
        if t.startswith("数据审计") and "v1.1" in t:
            for r in p.runs:
                if "v1.1" in r.text:
                    r.text = r.text.replace("v1.1", "v1.2")
    scope = None
    for p in doc.paragraphs:
        if p.text.strip().startswith("1") and "范围与数据边界" in p.text:
            scope = p
            break
    if scope is not None:
        b = doc.add_paragraph(style="List Bullet")
        r = b.add_run("第 5–6 周（v1.2）：自监督域内无相对增益；EDL 判别力略升但 ECE 0.122，不进入默认输出；"
                      "蒸馏学生 AUC 0.9475、ONNX 6.1 MB、CPU 3.08 ms；来源分层 rsna ECE 0.009 / kaggle 0.041。")
        r.font.name = BODY
        r._element.rPr.rFonts.set(qn("w:eastAsia"), BODY)
        r.font.size = Pt(10.5)
        scope._p.addprevious(b._p)

    doc.save(DST)
    print("saved", DST)


if __name__ == "__main__":
    main()