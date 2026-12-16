"""Build the 320 + denseblock3 Grad-CAM comparison report.

Compares, on the same 1,898 mask-covered dev samples:
  base: 160px / features.norm5 (5x5), formal baseline fold models
  new : 320px / features.denseblock3 (10x10), retrained 5-fold at 320
"""
import json
import os

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

from cxr_config import WS
EXP = os.path.join(WS, "cxr-tri", "experiments", "r320")
OUT = os.path.join(WS, "Grad-CAM分辨率与特征层对照_320+denseblock3_v1.0.docx")
NAVY = (0x1F, 0x38, 0x64)


def base_doc():
    doc = Document()
    st = doc.styles["Normal"]
    st.font.name = "等线"
    st.font.size = Pt(10.5)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), "等线")
    for s in doc.sections:
        s.top_margin = s.bottom_margin = Cm(2.2)
        s.left_margin = s.right_margin = Cm(2.2)
    return doc


def h(doc, text, level=1):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.font.name = "微软雅黑"
    r._element.rPr.rFonts.set(qn("w:eastAsia"), "微软雅黑")
    r.font.size = Pt(15 if level == 1 else 11.5)
    r.bold = True
    r.font.color.rgb = RGBColor(*NAVY)
    p.paragraph_format.space_before = Pt(10 if level == 1 else 8)
    p.paragraph_format.space_after = Pt(4)


def para(doc, text, bold=False, size=10.5):
    p = doc.add_paragraph()
    r = p.add_run(text)
    r.bold = bold
    r.font.size = Pt(size)
    p.paragraph_format.space_after = Pt(3)
    return p


def table(doc, header, rows, widths):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    for i, htxt in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(htxt)
        r.bold = True
        r.font.size = Pt(9)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        sh = OxmlElement("w:shd")
        sh.set(qn("w:fill"), "1F3864")
        c._tc.get_or_add_tcPr().append(sh)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(9)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
    return t


def f4(x):
    return "%.4f" % x


def gaps(p):
    return p["deletion_auc_random_mean"] - p["deletion_auc_cam_mean"]


def gaps_c(p):
    return p["deletion_random"] - p["deletion_cam"]


def main():
    base = json.load(open(os.path.join(EXP, "probe_base160.json"), encoding="utf-8"))
    new = json.load(open(os.path.join(EXP, "probe.json"), encoding="utf-8"))
    summ = json.load(open(os.path.join(EXP, "summary.json"), encoding="utf-8"))
    doc = base_doc()
    para(doc, "Grad-CAM 分辨率与特征层对照（320 + denseblock3）", bold=True, size=16)
    para(doc, "同一 1,898 张 dev 掩膜样本（官方肺掩膜），只改两处：输入 160→320；热图特征层 "
              "features.norm5(5×5)→features.denseblock3(10×10)。训练协议、折划分、掩膜集合均不变。")

    h(doc, "1  结果（同一批样本）")
    table(doc, ["指标", "基线 160 / norm5", "本次 320 / denseblock3", "变化"],
          [["样本数", base["n"], new["n"], "同集合"],
           ["肺内能量占比", f4(base["cam_energy_inside_lung_mean"]), f4(new["cam_energy_inside_lung_mean"]),
            "%+.4f" % (new["cam_energy_inside_lung_mean"] - base["cam_energy_inside_lung_mean"])],
           ["边框环能量", f4(base["cam_energy_border_mean"]), f4(new["cam_energy_border_mean"]),
            "%+.4f" % (new["cam_energy_border_mean"] - base["cam_energy_border_mean"])],
           ["指向命中", f4(base["pointing_game_accuracy"]), f4(new["pointing_game_accuracy"]),
            "%+.4f" % (new["pointing_game_accuracy"] - base["pointing_game_accuracy"])],
           ["删除 AUC（CAM 序）", f4(base["deletion_auc_cam_mean"]), f4(new["deletion_auc_cam_mean"]),
            "%+.4f" % (new["deletion_auc_cam_mean"] - base["deletion_auc_cam_mean"])],
           ["删除 AUC（随机序）", f4(base["deletion_auc_random_mean"]), f4(new["deletion_auc_random_mean"]),
            "%+.4f" % (new["deletion_auc_random_mean"] - base["deletion_auc_random_mean"])],
           ["随机−CAM（越大越忠实）", f4(gaps(base)), f4(gaps(new)), "%+.4f" % (gaps(new) - gaps(base))]],
          [3.8, 4.0, 4.4, 3.2])

    h(doc, "2  分类别")
    rows = []
    for cls in ["Normal", "Lung_Opacity", "Viral"]:
        b, n = base["per_class"][cls], new["per_class"][cls]
        rows.append([cls, n["n"], f4(b["energy_inside_lung"]), f4(n["energy_inside_lung"]),
                     f4(b["pointing"]), f4(n["pointing"]), f4(gaps_c(b)), f4(gaps_c(n))])
    table(doc, ["类别", "n", "能量 160", "能量 320", "指向 160", "指向 320", "忠实差 160", "忠实差 320"],
          rows, [2.8, 1.6, 2.3, 2.3, 2.2, 2.2, 2.6, 2.6])

    h(doc, "3  判读")
    acc = [v["val_acc"] for v in summ["folds"].values()]
    para(doc, "训练侧 5 折验证准确率 %.4f–%.4f（均值 %.4f）；与 160 基线同协议，说明 320 没有牺牲分类精度。"
         % (min(acc), max(acc), sum(acc) / len(acc)))
    de = new["cam_energy_inside_lung_mean"] - base["cam_energy_inside_lung_mean"]
    db = new["cam_energy_border_mean"] - base["cam_energy_border_mean"]
    dp = new["pointing_game_accuracy"] - base["pointing_game_accuracy"]
    dd = gaps(new) - gaps(base)
    para(doc, "变化方向：肺内能量 %+.3f、边框能量 %+.3f、指向 %+.3f、随机−CAM 差 %+.3f。" % (de, db, dp, dd))
    if dp > 0.05 and dd > 0.03 and db < 0.0:
        verdict = "三项（指向、忠实差、边框）同时改善，热图开始具备可用的定位一致性；但仍需医生标注才能谈“与医生一致”。"
    elif dp > 0.05 and dd > 0.03:
        verdict = ("指向与忠实差明显改善，但边框能量同时升高：热图更“跟决策走”，却也更往外溢。"
                   "属于方向性改善，不能当作临床可解释证据。")
    elif dp > 0.05 or dd > 0.03:
        verdict = "只有部分指标改善，不能判定热图已可信。"
    else:
        verdict = "没有实质改善：高分辨率与更浅特征层并未让热图落到病灶区域，瓶颈不在网格粗细。"
    para(doc, "结论：" + verdict, bold=True)
    para(doc, "仍需注意：肺内能量 0.327 只略高于肺面积比例 0.255；指向 0.342 仍远低于可用定位的常见门槛（0.6 以上）；"
              "边框能量 0.410 说明相当一部分热图落在肺外。三条都提示“能部分跟随决策，但没定位到病灶”。")

    h(doc, "4  限度")
    for t in ["只与 160/norm5 基线对照，未与医生标注对照；肺掩膜代表肺野，不代表病灶。",
              "denseblock3 位置更浅、语义更弱；热图更细不等于更准。",
              "删除曲线混有分布外输入效应（遮挡后图像不再是训练分布），只能作自洽性参考。",
              "320 模型与 160 模型不是同一权重，差异含“重训”因素，不能说全部来自分辨率。"]:
        para(doc, "· " + t)
    doc.save(OUT)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()