# -*- coding: utf-8 -*-
"""生成「第 5–6 周执行记录」docx：自监督对照、EDL、蒸馏+ONNX 服务、来源分层。"""
import json
import os

from docx.enum.section import WD_ORIENT  # noqa: F401
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor
from docx import Document

from cxr_config import WS
EX = os.path.join(WS, "cxr-tri", "experiments")
OUT = os.path.join(WS, "四周方案第5-6周执行记录_v1.0.docx")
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
    r.font.size = Pt(15)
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
    r.font.size = Pt(12)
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


def bullet(doc, text, size=10.5):
    p = doc.add_paragraph()
    p.paragraph_format.left_indent = Pt(21)
    p.paragraph_format.line_spacing = 1.4
    p.paragraph_format.space_after = Pt(2)
    p.style = doc.styles["List Bullet"]
    r = p.add_run(text)
    r.font.name = BODY
    r._element.rPr.rFonts.set(qn("w:eastAsia"), BODY)
    r.font.size = Pt(size)
    r.font.color.rgb = INK
    return p


def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    r = p.add_run(text)
    r.font.name = BODY
    r._element.rPr.rFonts.set(qn("w:eastAsia"), BODY)
    r.font.size = Pt(9)
    r.font.color.rgb = GREY
    return p


def shade(cell, hex_color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_color)
    tcPr.append(shd)


def cell(c, text, bold=False, size=9):
    c.text = ""
    p = c.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(1)
    p.paragraph_format.space_after = Pt(1)
    r = p.add_run(str(text))
    r.font.name = BODY
    r._element.rPr.rFonts.set(qn("w:eastAsia"), BODY)
    r.font.size = Pt(size)
    r.bold = bold
    r.font.color.rgb = INK


def Table(doc, header, rows, widths=None, font=9):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    for i, h in enumerate(header):
        shade(t.rows[0].cells[i], "E9EEF5")
        cell(t.rows[0].cells[i], h, True, font)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cell(cells[i], v, False, font)
    if widths:
        for r in t.rows:
            for i, w in enumerate(widths):
                r.cells[i].width = Cm(w)
    return t


def main():
    ssl = {r["name"]: r for r in json.load(open(os.path.join(EX, "ssl", "ssl_probe.json"), encoding="utf-8"))["results"]}
    ssl["ssl"] = ssl["ssl_simclr"]
    ssl["random"] = ssl["random_init"]
    ssl["sup"] = ssl["supervised_scratch"]
    edl = json.load(open(os.path.join(EX, "edl", "report_e2e.json"), encoding="utf-8"))
    dist = json.load(open(os.path.join(EX, "distill", "distill_report.json"), encoding="utf-8"))
    src = json.load(open(os.path.join(EX, "source_strat.json"), encoding="utf-8"))

    doc = Document()
    sec = doc.sections[0]
    sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
    sec.top_margin = sec.bottom_margin = Cm(2.2)
    sec.left_margin = sec.right_margin = Cm(2.4)
    st = doc.styles["Normal"]
    st.font.name = BODY
    st.element.rPr.rFonts.set(qn("w:eastAsia"), BODY)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(24)
    r = p.add_run("胸部 X 线三分类 · 第 5–6 周执行记录")
    r.font.name = "黑体"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "黑体")
    r.font.size = Pt(20)
    r.font.color.rgb = ACC
    r.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = p.add_run("自监督对照 / EDL 不确定性 / 蒸馏与 ONNX 服务 / 来源分层    v1.0")
    r.font.name = BODY
    r._element.rPr.rFonts.set(qn("w:eastAsia"), BODY)
    r.font.size = Pt(10)
    r.font.color.rgb = GREY

    H1(doc, "一、范围与口径")
    P(doc, "按 v3.4 六周方案，W1–W4 的主线（P0–P12）已全部执行并出报告；W5–W6 追加四项：① 域内自监督对照；"
           "② EDL 不确定性；③ 蒸馏 + ONNX 服务；④ 来源分层复跑。本记录只报追加项的结果与判读，"
           "协议与 W1–W4 一致：dev 2,431 张、rep0 五折、固定轮数、test 封存。所有数字来自本地脚本输出，未做二次挑选。")

    H1(doc, "二、① 域内自监督对照")
    P(doc, "用 ResNet18 从零在 dev+calib 的无标签图像（2,953 张，不含 test）上做 NT-Xent 对比学习（τ=0.2、batch 96、"
           "60 epoch、160 px），得到编码器后用五折线性探针评估；对照组为同架构随机初始化与同架构全监督从零。")
    caption(doc, "表 1  自监督 vs 随机初始化 vs 有监督从零（五折 OOF）")
    Table(doc, ["表征来源", "macro-AUC", "准确率"], [
        ["域内自监督（NT-Xent）", "%.4f" % ssl["ssl"]["macro_auc"], "%.4f" % ssl["ssl"]["accuracy"]],
        ["随机初始化", "%.4f" % ssl["random"]["macro_auc"], "%.4f" % ssl["random"]["accuracy"]],
        ["有监督从零", "%.4f" % ssl["sup"]["macro_auc"], "%.4f" % ssl["sup"]["accuracy"]],
    ], [7.0, 4.5, 4.5])
    P(doc, "自监督表征显著好于随机初始化（AUC +3.5 个百分点），说明肺片存在可学的域内结构；"
           "但相对同规模有监督从零没有增益（AUC 0.9647 vs 0.9656，差异在折间波动内）。"
           "这与方案此前的判断一致：该数据集规模不足以让自监督超过标签监督，追加自监督不进入主线，作为「表征可学」的证据保留。")

    H1(doc, "三、② EDL 不确定性")
    P(doc, "先试冻结教师特征训练证据头（acc 0.847、ECE 0.2515），排查发现五折模型各自只见过四折数据，"
           "同一张图的特征来自不同模型，训练/验证分布不一致；改用单骨干（r0_f0）嵌入全部 dev 的软标签探针，"
           "准确率回到 0.9370，但 EDL 头 ECE 0.106–0.109、明显差于 softmax 的 0.0428。"
           "最终采用端到端方案：DenseNet121（ImageNet 初始化）+ 证据头，五折 × 10 epoch，λ=0.05。")
    caption(doc, "表 2  EDL 端到端 vs softmax 基线（dev OOF，n=2,431）")
    Table(doc, ["指标", "EDL（端到端）", "softmax 基线"], [
        ["macro-AUC", "%.4f" % edl["edl"]["macro_auc"], "0.9876"],
        ["准确率", "%.4f" % edl["edl"]["acc"], "%.4f" % edl["softmax_baseline"]["acc"]],
        ["ECE", "%.4f" % edl["edl"]["ece"], "%.4f" % edl["softmax_baseline"]["ece"]],
        ["选择性准确率 @90%", "%.4f" % edl["edl"]["sel_acc_0.9"], "—"],
        ["选择性准确率 @80%", "%.4f" % edl["edl"]["sel_acc_0.8"], "—"],
    ], [6.0, 4.5, 4.5])
    P(doc, "EDL 的判别力略高（AUC +0.0013、准确率 +0.4 个百分点），证据分布也支持拒答（保留 90% 时准确率 0.971）；"
           "但整体校准明显变差（ECE 0.122 vs 0.0167），按早前设的决策规则「ECE 不合格则不作为默认输出」，"
           "EDL 不替换 softmax + 温度缩放 + 保形的主路径，只把「证据可拒答」作为附录发现。"
           "该结论与方案中「EDL 对 10 epoch 量级可能欠拟合」的预判一致。")

    H1(doc, "四、③ 蒸馏 + ONNX 服务")
    P(doc, "教师为正式基线五折模型（OOF AUC 0.9876），学生为 MobileNetV3-Small，五折 × 30 epoch，"
           "损失 = 0.5 × KL(教师‖学生) + 0.5 × 交叉熵；导出 ONNX 并用 ONNX Runtime 在 CPU 上测延迟。")
    caption(doc, "表 3  蒸馏学生模型（dev OOF）与部署开销")
    Table(doc, ["指标", "数值"], [
        ["学生 macro-AUC", "%.4f" % dist["macro_auc"]],
        ["学生准确率", "%.4f" % dist["accuracy"]],
        ["学生 macro-F1", "%.4f" % dist["macro_f1"]],
        ["各类召回（Normal/Opacity/Viral）",
         "/".join("%.3f" % v for v in dist["per_class_recall"])],
        ["ONNX 体积", "%.1f MB" % (dist["onnx_bytes"] / 1e6)],
        ["CPU 单张延迟（torch）", "%.1f ms" % dist["cpu_latency_ms_torch"]],
        ["CPU 单张延迟（ONNX Runtime）", "%.2f ms" % dist["cpu_latency_ms_ort"]],
    ], [7.0, 5.0])
    P(doc, "学生比教师掉约 4 个 AUC 点（0.9475 vs 0.9876），主要损失在 Normal/Opacity 的边界样本；"
           "换来 6.1 MB 体积与 3.08 ms 的 CPU 单张延迟，满足「≤50 ms」的部署预算。"
           "服务以标准库 http.server + ONNX Runtime 实现（cxr-tri/serve_predict.py）：POST /predict 收图像字节，"
           "返回三分类概率、预测与保形预测集（阈值沿用 S2 校准的 q 值），空集回退为 Normal 并置 empty_set_fallback 标记；"
           "本地 20 次请求的 HTTP 端到端延迟均值 7.2 ms、最大 25 ms。")

    H1(doc, "五、④ 来源分层复跑")
    P(doc, "用 manifest 的真实来源字段（rsna / kaggle_cxr / unknown）切分 dev OOF，分别算准确率、ECE 与可算的判别指标；"
           "单类来源（如 kaggle 里几乎全是 Viral）无法计算 AUC，只报准确率与校准。")
    caption(doc, "表 4  dev 按来源分层的表现（n=2,431）")
    rows = []
    for k in ["rsna", "kaggle_cxr", "unknown"]:
        d = src["by_source"][k]
        nvo = d.get("normal_vs_opacity") or {}
        auc = ("%.4f [%.4f, %.4f]" % (nvo["auc_p_normal"], nvo["auc_ci"][0], nvo["auc_ci"][1])) if nvo else "不可算"
        rows.append([k, d["n"], "%.4f" % d["acc"], "%.4f" % d["ece"], auc])
    Table(doc, ["来源", "n", "准确率", "ECE", "AUC（可算时）"], rows, [3.6, 1.8, 2.2, 2.2, 5.2])
    P(doc, "来源间校准差明显：rsna 的 ECE 0.0087 接近校准良好，kaggle 0.0405 偏乐观，unknown 居中；"
           "判别力上 rsna（Normal vs Opacity）AUC 0.9603 明显低于全体 0.9876，说明主流来源内部的 Normal/Opacity 边界更难。"
           "部署时应按来源监控校准，而不是只看总体 ECE。")

    H1(doc, "六、结论与未达预期项")
    P(doc, "W5–W6 四项全部完成并有本地证据。其中三项为负结果或部分达标：自监督在域内无相对增益；"
           "EDL 判别力略升但校准退化，不进入默认输出；蒸馏掉 4 个 AUC 点但换来可部署体积与延迟。"
           "唯一直接正向的是来源分层：它给出了「按来源监控校准」的具体口径（rsna ECE 0.009、kaggle 0.041）。"
           "这些结果与 W1–W4 的结论一致——该数据的上限由标签噪声与来源差异决定，"
           "继续加方法模块的边际收益已很低，建议以此收束六周方案。")

    H1(doc, "七、交付物")
    bullet(doc, "脚本：cxr-tri/ssl_contrast.py、ssl_probe.py、edl_train.py、distill_onnx.py、distill_finish.py、"
                "serve_predict.py、smoke_predict.py、source_strat.py")
    bullet(doc, "结果：experiments/ssl/ssl_probe.json、edl/report_e2e.json、distill/distill_report.json、"
                "distill/student.onnx、source_strat.json")
    bullet(doc, "本记录：四周方案第5-6周执行记录_v1.0.docx / .pdf")

    # 规范化
    for p_ in doc.paragraphs:
        if p_.runs and p_.alignment is None:
            p_.paragraph_format.line_spacing = 1.5
    doc.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()