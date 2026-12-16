# -*- coding: utf-8 -*-
"""v3.5 → v3.6：回写 W5–W6 追加实验编号 P13–P16（16.5）与 §6.2 说明。"""
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from cxr_config import WS
SRC = os.path.join(WS, "胸部X线三分类项目_进阶技术方案_v3.5.docx")
DST = os.path.join(WS, "胸部X线三分类项目_进阶技术方案_v3.6.docx")
BODY = "宋体"
ACC = RGBColor(0x0F, 0x3D, 0x5C)
GREY = RGBColor(0x60, 0x60, 0x60)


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


def P(doc, text, size=10.5):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.first_line_indent = Pt(21)
    r = p.add_run(text)
    r.font.name = BODY
    r._element.rPr.rFonts.set(qn("w:eastAsia"), BODY)
    r.font.size = Pt(size)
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
    doc = Document(SRC)
    ps = [p for p in doc.paragraphs if p.text.strip()]

    # 1) 版本注记与版本表
    for p in ps:
        t = p.text
        if "v3.5 变更" in t:
            for r in p.runs:
                if "v3.5" in r.text:
                    r.text = ("v3.6 变更（相对 v3.5）：回写第 4 周追加实验编号 P13–P16 与结果（见 16.5），"
                              "十二步主干与三周主线口径不变。v3.5 变更：仅调整计划命名与周口径——四周主线改为三周主线"
                              "（W1 合并地基与基线、W2 方法、W3 决策），第 5–6 周改为第 4 周及以后扩展。")
            break
    for r in doc.tables[0].rows[0].cells[1].paragraphs[0].runs:
        if "v3.5" in r.text:
            r.text = r.text.replace("v3.5", "v3.6").replace(
                "含执行结果回写", "含执行结果与追加实验回写")

    # 2) §6.2 十二步表后加一句
    spine = doc.tables[19]
    note = doc.add_paragraph()
    note.paragraph_format.line_spacing = 1.5
    note.paragraph_format.space_before = Pt(2)
    r = note.add_run("追加说明：W5–W6 另设 P13–P16（域内自监督对照、EDL 不确定性、蒸馏+ONNX 服务、来源分层），"
                     "不属于十二步主干，结果与判读见 16.5。")
    r.font.name = BODY
    r._element.rPr.rFonts.set(qn("w:eastAsia"), BODY)
    r.font.size = Pt(10)
    spine._tbl.addnext(note._p)

    # 3) 在 16.4 之后、附录 A 之前插入 16.5
    anchor = None
    for p in ps:
        if p.text.strip().startswith("附录 A"):
            anchor = p
            break
    if anchor is None:
        raise SystemExit("appendix A not found")

    H2(doc, "16.5  W5–W6 追加实验（P13–P16）")
    P(doc, "三周主线（P0–P12）完成后，按六周计划追加了四项实验，编号 P13–P16，协议与主线一致：dev 2,431 张、rep0 五折、"
           "固定轮数、test 封存。它们回答的是「还有没有便宜的正向收益」，不是主线交付项。")
    rows = [
        ["P13", "域内自监督对照", "NT-Xent 表征 AUC 0.9647；随机初始化 0.9294；有监督从零 0.9656", "完成，无相对增益"],
        ["P14", "EDL 不确定性", "AUC 0.9889、ECE 0.122；softmax 基线 ECE 0.0167；保留 90% 时选择性准确率 0.971", "完成，不进入默认输出"],
        ["P15", "蒸馏 + ONNX 服务", "学生 AUC 0.9475；ONNX 6.1 MB；CPU 3.08 ms；HTTP /predict 均值 8.8 ms", "完成，满足部署预算"],
        ["P16", "来源分层复跑", "rsna ECE 0.0087、kaggle 0.0405；rsna Normal/Opacity AUC 0.9603", "完成，给出监控口径"],
    ]
    caption(doc, "表 16-1  W5–W6 追加实验（P13–P16）")
    t = Table(doc, ["编号", "内容", "关键数字", "状态"], rows, [1.5, 3.2, 9.3, 3.2])
    P(doc, "四项里三项是负结果或部分达标：自监督相对同规模有监督无增益；EDL 判别力略升但校准退化，按既有规则不替换主路径；"
           "蒸馏掉约 4 个 AUC 点，换来 6.1 MB 体积与 3 ms 级 CPU 延迟。唯一直接正向的是来源分层——它给出了「按来源监控校准」"
           "的具体口径（rsna ECE 0.009、kaggle 0.041），并解释了总体 ECE 0.0167 掩盖了什么。"
           "因此 P13–P16 不改变第 16.4 节的结论边界，只把「继续加方法模块的边际收益已很低」落到具体数字上。")

    # 把新增的 16.5 内容整体移到附录 A 之前
    body = doc.element.body
    kids = [el for el in body]
    start = None
    for i, el in enumerate(kids):
        if el.tag.endswith("}p") and "".join(el.itertext()).startswith("16.5"):
            start = i
            break
    new_els = [el for el in kids[start:] if el is not body.find(qn("w:sectPr"))]
    for el in new_els:
        anchor._p.addprevious(el)

    # 4) 16.1 首段补一句指向
    for p in doc.paragraphs:
        if p.text.strip().startswith("本章回写三周主线的实际执行结果"):
            r = p.add_run(" 追加实验 P13–P16 见 16.5。")
            r.font.name = BODY
            r._element.rPr.rFonts.set(qn("w:eastAsia"), BODY)
            r.font.size = Pt(10.5)
            break

    doc.save(DST)
    print("saved", DST)


if __name__ == "__main__":
    main()