# -*- coding: utf-8 -*-
"""Generate《审计整改记录：来源匹配、frozen_v2 与同样本对照》(v1.0)."""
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
CX = os.path.join(WS, "cxr-tri")
MAN = os.path.join(CX, "manifests", "frozen_v2")
RES = os.path.join(CX, "experiments", "frozen_v2_results")

NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2E, 0x74, 0xB5)
GRAY = RGBColor(0x59, 0x59, 0x59)
BODY, HEAD = "等线", "微软雅黑"

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.top_margin, sec.bottom_margin = Cm(2.3), Cm(2.2)
sec.left_margin, sec.right_margin = Cm(2.4), Cm(2.4)

st = doc.styles["Normal"]
st.font.name = BODY
st.font.size = Pt(10.5)
st.element.rPr.rFonts.set(qn("w:eastAsia"), BODY)


def run_font(r, ea=BODY, size=10.5, bold=False, color=None):
    r.font.name = "Calibri"
    r.font.size = Pt(size)
    r.bold = bold
    r._element.rPr.rFonts.set(qn("w:eastAsia"), ea)
    if color is not None:
        r.font.color.rgb = color


def h1(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    r = p.add_run(text)
    run_font(r, HEAD, 14, True, NAVY)
    pPr = p._p.get_or_add_pPr()
    o = OxmlElement("w:outlineLvl"); o.set(qn("w:val"), "0"); pPr.append(o)


def h2(text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    r = p.add_run(text)
    run_font(r, HEAD, 11.5, True, BLUE)
    pPr = p._p.get_or_add_pPr()
    o = OxmlElement("w:outlineLvl"); o.set(qn("w:val"), "1"); pPr.append(o)


def para(text, after=6, size=10.5):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(after)
    p.paragraph_format.line_spacing = 1.45
    r = p.add_run(text)
    run_font(r, BODY, size)
    return p


def table(headers, rows, widths, size=8.8):
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    wsum = sum(widths)
    if wsum > 16.2:
        widths = [round(w * 16.2 / wsum, 2) for w in widths]
    hdr = t.rows[0]
    for i, h in enumerate(headers):
        c = hdr.cells[i]
        c.width = Cm(widths[i])
        sh = OxmlElement("w:shd"); sh.set(qn("w:fill"), "1F3864")
        c._tc.get_or_add_tcPr().append(sh)
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        run_font(r, HEAD, size, True, RGBColor(0xFF, 0xFF, 0xFF))
    for ri, row in enumerate(rows):
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].width = Cm(widths[i])
            p = cells[i].paragraphs[0]
            p.paragraph_format.line_spacing = 1.15
            r = p.add_run(str(v))
            run_font(r, BODY, size, i == 0)
    return t


# ---------------- data ----------------
audit = list(csv.DictReader(open(os.path.join(MAN, "link_audit_v2.csv"), newline="", encoding="utf-8")))
amb = [a for a in audit if a["action"] == "ambiguous_kept_best"]
marg = sorted(float(a["corr_margin"]) for a in amb if a["corr_margin"])
summ = json.load(open(os.path.join(MAN, "split_summary_v2.json"), encoding="utf-8"))
sres = json.load(open(os.path.join(RES, "same_sample_summary.json"), encoding="utf-8"))
meta = json.load(open(os.path.join(RES, "run_meta.json"), encoding="utf-8"))
occl = sres.get("occlusion", {})

# --------------- page 1 ---------------
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
p.paragraph_format.space_before = Pt(60)
r = p.add_run("审计整改记录")
run_font(r, HEAD, 26, True, NAVY)

p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("来源回溯修正 · frozen_v2 划分 · 同样本对照与遮挡评估")
run_font(r, HEAD, 12, False, GRAY)

para("", after=10)
para("对照 2026-12-09 审计意见（产物与代码审计）逐条整改。所有数字来自 frozen_v2 产物与 frozen_v2_results 目录，"
     "脚本、随机种子、OOF 概率与权重均已落盘，可独立重算。", 10)

h1("1　审计意见与整改状态")
table(["审计问题", "认定", "本次处理"], [
    ["肺野臂与全图臂样本数不同（2,071 vs 2,432）", "成立", "frozen_v2 上重跑：四臂共用同一匹配子集（n=1,898）与同一折/种子/轮数"],
    ["来源回溯存在一对多匹配（210 个原始文件、291 条额外匹配）", "成立", "按 corr 最高者保留、其余降级为「来源未知」；新增 margin 审计列"],
    ["近重复跨折/跨集合（15 对 pHash≤4）", "成立", "frozen_v2 以 md5 + 同源 original + 同类 pHash≤4 三路绑定重划；复核跨集合违规为 0"],
    ["缺「仅二值掩膜」形状对照", "成立", "新增 maskonly 臂：只输入二值掩膜，检验肺形状本身是否可分"],
    ["只证明「边缘可分」，未证明「原模型依赖边缘」", "成立", "对 full 臂权重做原图 / 去边缘 / 肺野限定三输入的遮挡评估"],
    ["训练未固定种子、缺 OOF 与权重", "成立", "seed_all() 固定 random/numpy/torch/cudnn；保存 oof_*.csv 与 weights/*.pt"],
    ["跨来源实验混淆「来源」与「异常定义」", "成立", "改称「跨来源且跨异常类型的迁移哨兵」，删除「三分类只会更低」的推断"],
], [7.4, 1.6, 7.2], 8.6)
para("表 1　问题—处理对照。P6 正式基线、校准/保形、独立测试评估不在本次范围内，见第 6 节。", 8.5, 9)

h1("2　来源回溯修正")
para(f"原表 {len(open(os.path.join(CX, 'manifests', 'orig_link.csv'), encoding='utf-8').readlines()) - 1} 条匹配指向"
     f" {len({r['original'] for r in csv.DictReader(open(os.path.join(CX, 'manifests', 'orig_link.csv'), newline='', encoding='utf-8'))})} 个原始文件；"
     f"其中 {len(amb)} 组为「一对多且本地图像 md5 不同」，判定为歧义。处理规则：每组保留相关系数最高者（同分看汉明距离），"
     f"其余 {summ['excluded_reasons']['unlinked_ambiguous']} 张降级为「来源未知」——它们仍参与建模，但不参与来源分层、不提供掩膜。", 8)
para(f"歧义组的相关系数 margin（最高减次高）中位数 {marg[len(marg) // 2]:.4f}，最小 {marg[0]:.4f}；"
     f"margin < 0.01 的有 {sum(1 for m in marg if m < 0.01)} 组，是最可能纠错的一批，已逐组写入 link_audit_v2.csv 供人工复核。"
     "另有 4 组一对多属于「同一图像在本地重复出现」（md5 相同），直接绑定为同一簇，不删除。", 8)

h1("3　frozen_v2 划分")
para(f"frozen_v2 保留 {summ['kept']} 张，排除 {summ['excluded']} 张（跨类 pHash≤4 的一对近重复，Normal 与 Lung_Opacity 各 1 张，"
     "无法绑定到同一类别簇，整体隔离并记录）。绑定规则：md5 相同、同源 original 相同、同类 pHash≤4，三者取并集成簇后按类分层重划。", 8)
split = summ["splits"]
table(["集合", "Normal", "Lung_Opacity", "Viral", "合计"], [
    [s, split[s].get("Normal", 0), split[s].get("Lung_Opacity", 0), split[s].get("Viral Pneumonia", 0),
     sum(split[s].values())] for s in ["dev", "calib", "test"]
], [4.0, 3.0, 3.4, 2.6, 2.6])
para(f"跨集合违规复核：md5 {summ['cross_split_violations']['md5']} 处、同源 original {summ['cross_split_violations']['orig']} 处、"
     f"pHash≤4 {summ['cross_split_violations']['phash']} 处。frozen_v2 作为新协议基线，frozen_v1 保留为审计历史，不覆盖、不删除。", 8)

# ---------------- same-sample ----------------
h1("4　同样本四臂对照（修正版的 A/B/C）")
arms = ["full", "border", "lung", "maskonly"]
label = {"full": "A 完整图", "border": "B 仅边缘环", "lung": "C 仅肺野", "maskonly": "F 仅二值掩膜"}
rows = []
for a in arms:
    d = sres[a]
    rows.append([label[a], f"{d['macro_auc_mean']:.4f} ± {d['macro_auc_std']:.4f}",
                 f"[{d['macro_auc_ci95'][0]:.4f}, {d['macro_auc_ci95'][1]:.4f}]",
                 f"{d['macro_f1_mean']:.4f}"])
table(["对照", "macro-AUC（5 折均值 ± std）", "95% CI（OOF bootstrap）", "macro-F1"], rows, [4.6, 6.0, 5.2, 3.0])
para(f"四臂共用同一批 {meta['n']} 张图像（三类 {meta['classes'][0]}/{meta['classes'][1]}/{meta['classes'][2]}）、"
     f"同一 5 折（frozen_v2 rep0）、同一随机种子基数 {meta['seed_base']}、同一 3 epoch 与优化器；只改输入像素。"
     "因此 A/B/C 之间的差不再混入样本量差异。", 8)
para("读法：B 臂高说明「肺外存在强类相关信号」，C 臂高说明「肺野区域内存在可分信息」；F 臂回答「只看肺的几何形状能否分类」。"
     "三者都不等于「模型在看病灶」，后者由第 5 节的同模型遮挡评估回答。", 8)

h1("5　同一模型的遮挡评估（原模型依赖什么）")
if occl:
    rows = [["原图", f"{occl['original']['macro_auc']:.4f}", f"[{occl['original']['macro_auc_ci95'][0]:.4f}, {occl['original']['macro_auc_ci95'][1]:.4f}]", f"{occl['original']['macro_f1']:.4f}"],
            ["去边缘（外圈 20px 置零）", f"{occl['edge_zeroed']['macro_auc']:.4f}", f"[{occl['edge_zeroed']['macro_auc_ci95'][0]:.4f}, {occl['edge_zeroed']['macro_auc_ci95'][1]:.4f}]", f"{occl['edge_zeroed']['macro_f1']:.4f}"],
            ["肺野限定（掩膜外置零）", f"{occl['lung_limited']['macro_auc']:.4f}", f"[{occl['lung_limited']['macro_auc_ci95'][0]:.4f}, {occl['lung_limited']['macro_auc_ci95'][1]:.4f}]", f"{occl['lung_limited']['macro_f1']:.4f}"]]
    table(["full 臂权重 × 输入变体", "macro-AUC", "95% CI", "macro-F1"], rows, [6.4, 4.4, 5.2, 3.2])
    para("这是同一组权重、同一批验证图像上的三种输入，不重新训练。若去掉边缘后性能基本不掉，说明原模型主要依赖肺内；"
         "若明显下降，说明原模型的内部高分里确实混有边缘贡献。", 8)
else:
    para("（遮挡评估未完成，待补。）", 8)

h1("6　可复现证据与仍未完成的部分")
para(f"已落盘：run_meta.json（torch {meta['torch']}、CUDA {meta['cuda']}、{meta['device']}、seed 基数 {meta['seed_base']}）、"
     "weights/ 下每臂每折 state_dict、oof_{arm}.csv 与 oof_occl_*.csv（逐样本三类概率），据此可独立重算 AUC、CI 与混淆矩阵。", 8)
para("仍未完成（未计入本次整改）：① P6 正式基线——frozen_v2、5 折 × 3 重复、完整训练轮数与早停；② 温度缩放与 Mondrian 保形的正式校准；"
     "③ 独立测试集的一次正式评估；④ 方案 v3.3 与专项报告的结论段落按本轮结果回写。", 8)

doc.save(os.path.join(WS, "审计整改记录_来源匹配与同样本对照_v1.0.docx"))
print("saved")