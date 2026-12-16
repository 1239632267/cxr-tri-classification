"""Merge the closing items into the final report: Grad-CAM negative result,
320+block3 comparison, P9 ensemble, number-provenance note, deployment rules.
Produces 胸部X线三分类项目_结题报告_v1.1.docx
"""
import json
import os

from docx import Document
from docx.shared import Pt, Cm, RGBColor
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

from cxr_config import WS
SRC = os.path.join(WS, "胸部X线三分类项目_结题报告_v1.0.docx")
OUT = os.path.join(WS, "胸部X线三分类项目_结题报告_v1.1.docx")
EXP = os.path.join(WS, "cxr-tri", "experiments")


def load(p):
    return json.load(open(p, encoding="utf-8"))


def copy_run_fmt(dst_run, src_run):
    dst_run.font.size = src_run.font.size
    dst_run.font.bold = src_run.font.bold
    dst_run.font.name = src_run.font.name
    if src_run.font.color and src_run.font.color.rgb is not None:
        dst_run.font.color.rgb = src_run.font.color.rgb
    rf = dst_run._element.get_or_add_rPr()
    rf.rFonts.set(qn("w:eastAsia"), src_run.font.name or "等线")


def add_before(doc, target_p, text, src_para, space_before=None):
    p = target_p.insert_paragraph_before(text)
    copy_run_fmt(p.runs[0], src_para.runs[0])
    if space_before is not None:
        p.paragraph_format.space_before = Pt(space_before)
    p.paragraph_format.space_after = Pt(3)
    return p


def add_table_before(doc, target_p, header, rows, widths):
    t = doc.add_table(rows=1, cols=len(header))
    t.style = "Table Grid"
    for i, htxt in enumerate(header):
        c = t.rows[0].cells[i]
        c.text = ""
        r = c.paragraphs[0].add_run(htxt)
        r.bold = True
        r.font.size = Pt(8.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        sh = OxmlElement("w:shd")
        sh.set(qn("w:fill"), "1F3864")
        c._tc.get_or_add_tcPr().append(sh)
    for row in rows:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            r = cells[i].paragraphs[0].add_run(str(v))
            r.font.size = Pt(8.5)
    for row in t.rows:
        for i, w in enumerate(widths):
            row.cells[i].width = Cm(w)
    target_p._p.addprevious(t._tbl)
    return t


def main():
    doc = Document(SRC)
    ps = doc.paragraphs
    h6 = ps[22]      # "6  机制实验"
    body = ps[23]    # 解读 paragraph
    p7 = ps[24]      # "7  结论与限度"
    p8 = ps[25]      # "8  交付物索引"

    base = load(os.path.join(EXP, "r320", "probe_base160.json"))
    new = load(os.path.join(EXP, "r320", "probe.json"))
    p9 = load(os.path.join(EXP, "p9_ensemble", "summary.json"))

    ps[2].runs[0].text = ps[2].runs[0].text.replace("限度", "限度 · v1.1")

    add_before(doc, ps[10], "机制补强（v1.1）：Grad-CAM 在 1,898 张掩膜子集上定位失效（肺内能量 0.298、指向 0.270、"
                            "删除曲线与随机无差）；把输入提到 320、特征层换到 denseblock3 后指向升到 0.342、"
                            "删除曲线的 CAM−随机差从 0.020 升到 0.099，但边框能量同时从 0.314 升到 0.410，只算方向性改善。", ps[25])

    add_before(doc, p7, "6.1  Grad-CAM 定位失效与 320 + denseblock3 对照", h6, 10)
    add_before(doc, p7, "同一批 1,898 张 dev 掩膜样本，只改两处：输入 160→320；热图特征层 features.norm5（5×5）"
                        "→ features.denseblock3（10×10）。其余协议、折划分、掩膜集合不变。", body)
    add_table_before(doc, p7, ["指标", "160 / norm5", "320 / block3", "变化"],
                     [["肺内能量占比", "%.4f" % base["cam_energy_inside_lung_mean"], "%.4f" % new["cam_energy_inside_lung_mean"],
                       "%+.3f" % (new["cam_energy_inside_lung_mean"] - base["cam_energy_inside_lung_mean"])],
                      ["边框环能量", "%.4f" % base["cam_energy_border_mean"], "%.4f" % new["cam_energy_border_mean"],
                       "%+.3f" % (new["cam_energy_border_mean"] - base["cam_energy_border_mean"])],
                      ["指向命中", "%.4f" % base["pointing_game_accuracy"], "%.4f" % new["pointing_game_accuracy"],
                       "%+.3f" % (new["pointing_game_accuracy"] - base["pointing_game_accuracy"])],
                      ["删除 AUC（CAM 序）", "%.4f" % base["deletion_auc_cam_mean"], "%.4f" % new["deletion_auc_cam_mean"],
                       "%+.3f" % (new["deletion_auc_cam_mean"] - base["deletion_auc_cam_mean"])],
                      ["删除 AUC（随机序）", "%.4f" % base["deletion_auc_random_mean"], "%.4f" % new["deletion_auc_random_mean"],
                       "%+.3f" % (new["deletion_auc_random_mean"] - base["deletion_auc_random_mean"])],
                      ["随机−CAM（越大越忠实）",
                       "%.4f" % (base["deletion_auc_random_mean"] - base["deletion_auc_cam_mean"]),
                       "%.4f" % (new["deletion_auc_random_mean"] - new["deletion_auc_cam_mean"]),
                       "%+.3f" % ((new["deletion_auc_random_mean"] - new["deletion_auc_cam_mean"]) -
                                  (base["deletion_auc_random_mean"] - base["deletion_auc_cam_mean"]))]],
                     [3.6, 3.4, 3.4, 2.6])
    add_before(doc, p7, "判读：指向与删除曲线明显改善，说明热图更「跟着决策走」；但肺内能量只从 0.298 升到 0.327"
                        "（肺面积 0.255），边框能量从 0.314 升到 0.410，注意力仍然外溢。320 模型 5 折验证准确率 "
                        "0.936–0.940，与 160 基线同量级，所以差异不是分类退化造成的。结论维持「方向性改善，"
                        "不能作为看肺或定位的证据」。", body)

    add_before(doc, p7, "6.2  集成评估（P9）", h6, 8)
    add_before(doc, p7, "三模型集成（每段只用未在 3,475 张上训练过的模型，3 重复平均）OOF macro-AUC "
                        "%.4f，95%% CI [%.4f, %.4f]；与最强单模型配对 Δ 为 %+.4f，CI [%.4f, %.4f]。"
                        % (p9["ensemble"]["macro_auc"], p9["ensemble"]["macro_auc_ci95"][0], p9["ensemble"]["macro_auc_ci95"][1],
                           p9["paired_delta_vs_rep0"]["delta"], p9["paired_delta_vs_rep0"]["ci95"][0], p9["paired_delta_vs_rep0"]["ci95"][1]), body)
    add_before(doc, p7, "判读：提升幅度落在 0 附近、置信区间跨 0，不显著。上线性与可解释性都不如单模型，"
                        "因此不把集成作为交付配置，只在档案里保留为「未显著」的对照。", body)

    add_before(doc, p7, "6.3  数字口径说明", h6, 8)
    add_before(doc, p7, "早期 CAM 报告的删除曲线 0.4602 / 0.4554 是旧 probe 实现（逐样本单张前向）；本次统一改为"
                        "批量实现，并在同一批 1,898 张上重算基线，得到 0.6820 / 0.7023。两套数不可混用；"
                        "v1.1 起一律引用重算口径，旧数值仅作为历史记录保留在早期文档中。", body)

    add_before(doc, p8, "8  部署运行规则（只写规则，不实现服务）", h6, 10)
    for t in [
        "输入：单张 299×299 RGB 胸片；先做质量检查——灰度化后方差低于阈值、尺寸异常、或检测为非胸片时拒答，"
        "不进入模型。",
        "输出：三类概率 + 预测类 + Mondrian 预测集合（α=0.10，q 固定为 0.9909 / 0.9904 / 0.9896，不随流量调整）。",
        "空集回退：集合为空时回退到 argmax，响应中显式标记 fallback=true；空集比例在 test 上为 6.92%，"
        "不允许用事后调 q 来压低。",
        "覆盖率告警：滚动 100 例覆盖率低于 0.88（名义 0.90 减 2 个点）触发告警并记录；低于 0.85 暂停自动决策转人工。",
        "Normal 类特别规则：test 上 Normal 覆盖仅 0.861，对 Normal 预测要求 p ≥ 0.90 或转人工复核。",
        "温度：T=0.8539 固定；更换骨干或数据分布后必须重新校准，不得沿用。",
        "日志：只存输入哈希、三类概率、预测集合与 fallback 标记；不保存原始影像（隐私）。",
        "免责声明：非诊断用途，不得作为唯一依据；类别与来源高度绑定，跨院、跨设备泛化未经验证。",
    ]:
        add_before(doc, p8, "· " + t, body)

    p8.runs[0].text = p8.runs[0].text.replace("8  交付物索引", "9  交付物索引")

    doc.save(OUT)
    print("saved", OUT, flush=True)


if __name__ == "__main__":
    main()