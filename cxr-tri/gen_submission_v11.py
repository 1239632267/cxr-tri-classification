# -*- coding: utf-8 -*-
"""Build the 4-5 page submission report with a 'what's next' section."""
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from cxr_config import WS
OUT = os.path.join(WS, "胸部X线三分类_项目总结_提交版_v1.3.docx")

NAVY = RGBColor(0x1F, 0x38, 0x64); BLUE = RGBColor(0x2E, 0x74, 0xB5)
GREY = RGBColor(0x59, 0x59, 0x59); BODY = RGBColor(0x26, 0x26, 0x26)

doc = Document()
s = doc.sections[0]
s.page_width, s.page_height = Cm(21.0), Cm(29.7)
s.left_margin = s.right_margin = Cm(2.4)
s.top_margin = Cm(2.2); s.bottom_margin = Cm(2.0)


def _cn(r, f="等线"):
    r.font.name = f; r._element.rPr.rFonts.set(qn("w:eastAsia"), f)


def para(t="", size=10.5, color=BODY, before=0, after=5, indent=0.74,
         align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(before); pf.space_after = Pt(after); pf.line_spacing = 1.45
    if indent:
        pf.first_line_indent = Cm(indent)
    p.alignment = align
    r = p.add_run(t); r.font.size = Pt(size); r.font.bold = bold
    r.font.color.rgb = color; _cn(r)


def h1(t):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(12); pf.space_after = Pt(4); pf.keep_with_next = True
    r = p.add_run(t); r.font.size = Pt(13.5); r.font.bold = True
    r.font.color.rgb = NAVY; _cn(r, "微软雅黑")


def h2(t):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(7); pf.space_after = Pt(3); pf.keep_with_next = True
    r = p.add_run(t); r.font.size = Pt(11); r.font.bold = True
    r.font.color.rgb = NAVY; _cn(r, "微软雅黑")


def bullet(t, size=9.5):
    p = doc.add_paragraph(style="List Bullet"); pf = p.paragraph_format
    pf.space_before = Pt(0); pf.space_after = Pt(2); pf.line_spacing = 1.35
    pf.left_indent = Cm(0.85); pf.first_line_indent = Cm(-0.4)
    r = p.add_run(t); r.font.size = Pt(size); r.font.color.rgb = BODY; _cn(r)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), fill); tcPr.append(sh)


def table(headers, rows, widths, size=8.5):
    tot = sum(widths)
    if tot > 16.2:
        widths = [round(w * 16.2 / tot, 2) for w in widths]
    t = doc.add_table(rows=1, cols=len(headers)); t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER; t.autofit = False
    for j, hd in enumerate(headers):
        c = t.rows[0].cells[j]; c.width = Cm(widths[j]); shade(c, "1F3864")
        p = c.paragraphs[0]; p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(hd); r.font.size = Pt(size); r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF); _cn(r)
    for i, row in enumerate(rows):
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].width = Cm(widths[j])
            if i % 2 == 1:
                shade(cells[j], "F4F6FA")
            p = cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(v)); r.font.size = Pt(size); r.font.color.rgb = BODY; _cn(r)
    para("", after=2)


# ---------- title block ----------
para("胸部 X 线三分类项目", size=10, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=2)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("项目总结与后续计划"); r.font.size = Pt(22); r.font.bold = True; r.font.color.rgb = NAVY
_cn(r, "微软雅黑")
para("正常 / 肺部阴影 / 病毒性肺炎三分类 · Lung X-Ray Image 3,475 张 · v1.1 · 2026-12-10",
     size=9, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)

# ---------- 0 摘要 ----------
h1("0  摘要")
para("已完成从数据治理到可靠性评估的主线：正式基线 dev OOF macro-AUC 0.9845，test 单次 0.9851（95% CI 0.977–0.992），"
     "温度校准与 Mondrian 保形有经验覆盖（0.906），消融与遮挡实验暴露了肺外依赖，Grad-CAM 在本模型上失效。"
     "项目结论是「内部可信基线 + 显式捷径暴露 + 可复现记录」，不是临床可用的分类器。"
     "按三周方案对照：W1（地基与基线）与 W3（决策层）已完成，W2（多任务与增强消融）未做；第 4 周起的研究级扩展只完成了来源分层复跑。")

# ---------- 1 数据 ----------
h1("1  数据与划分")
para("原始 3,475 张（299×299）：Normal 1,250、Lung_Opacity 1,125、Viral 1,100。去重后 5 组类内重复，"
     "感知哈希发现 1 对跨类近重复（已隔离），最终 3,473 张。", indent=0.74)
table(["集合", "总数", "Normal", "Lung_Opacity", "Viral", "用途"], [
    ["dev", "2,431", "874", "787", "770", "5 折×3 重复训练与选型"],
    ["calib", "522", "188", "169", "165", "温度缩放 + 保形"],
    ["test", "520", "187", "168", "165", "一次性最终评估"],
], [2.2, 2.0, 2.2, 2.8, 1.8, 5.2])
para("划分按 MD5 簇约束，跨集合 MD5、原始文件、pHash 违规均为 0。官方肺掩膜覆盖 dev 1,898 张（78.1%），"
     "分类别纳入率 86.4% / 77.4% / 69.4%——掩膜相关结论只代表该子集。", indent=0.74)

# ---------- 2 方法 ----------
h1("2  方法")
bullet("基线：DenseNet121（ImageNet 预训练，160×160，标准化），AdamW 1e-4、10 轮、label smoothing 0.05，"
       "dev 5 折×3 重复共 15 个模型，不用外层验证折早停。")
bullet("可靠性：calib 分层切 A/B，A 拟合温度（T=0.854），B 拟合 Mondrian 分位数（α=0.10）；test 只评一次。")
bullet("机制：四臂输入消融（完整 / 仅肺野 / 仅边缘 / 仅掩膜几何）、推理期消融、遮挡训练、Grad-CAM 与删除曲线。")
bullet("补测：corruption 四族、20 轮收敛、低 margin 敏感性、3 模型集成（每样本只用未训练过它的模型）。")

h2("2.1  协议参数")
table(["项目", "设置", "说明"], [
    ["骨干 / 输入", "DenseNet121 / 160×160", "ImageNet 均值方差标准化"],
    ["优化", "AdamW 1e-4，wd 1e-4，cosine，batch 64", "10 轮，无早停"],
    ["损失", "交叉熵 + label smoothing 0.05", "—"],
    ["重复", "5 折 × 3 重复 = 15 模型", "每次运行存配置哈希与权重"],
    ["校准", "calib 分层切 A=260 / B=262", "A 拟合温度，B 拟合分位数"],
    ["保形", "Mondrian，α=0.10，按类顺序统计量", "覆盖与集合在 test 报一次"],
], [3.4, 7.2, 5.6])

# ---------- 3 结果 ----------
h1("3  结果")
h2("3.1  主要数字")
table(["项目", "结果"], [
    ["dev 合并 OOF macro-AUC", "0.9845（重复 0.9836–0.9855；折均值 0.9846 ± 0.0046）"],
    ["dev OOF macro-F1 / 分类别召回", "0.9398 / 0.917、0.906、0.990"],
    ["test 单次", "AUC 0.9851（0.9771–0.9919）、acc 0.9154、F1 0.9173、ECE 0.0368"],
    ["保形（test）", "覆盖 0.9058、集合 1.22 类、空集 6.9%、Normal 类覆盖 0.861"],
    ["稳健性", "高斯 σ=0.05：acc 0.619 / AUC 0.905；平均相对错误上升 12.64"],
    ["集成", "0.9876，配对 Δ +0.0031（CI −0.0023~+0.0086，不显著）"],
], [5.0, 11.2])

h2("3.2  机制：模型实际用了哪里")
table(["配置", "macro-AUC（n=1,898）", "读法"], [
    ["完整图", "0.9845", "基准"],
    ["仅肺野", "0.9808", "肺内信息充足"],
    ["仅边缘（20px 环）", "0.9493", "肺外纹理足以分类"],
    ["仅掩膜几何", "0.9523", "轮廓形状本身可分类"],
    ["推理期去边缘", "0.8396（−0.1446）", "已训练模型依赖肺外像素"],
    ["遮挡训练后仅肺外", "0.9161（+0.0859）", "遮挡未消除肺外依赖"],
], [4.6, 5.2, 6.4])
para("Grad-CAM 在 1,898 张上肺内能量 0.298（掩膜面积 0.255）、指向 0.270、删除曲线 0.4602 vs 随机 0.4554："
     "定位失效，不能作为「看肺」证据。定位问题以输入消融为准。", indent=0.74)

h2("3.3  可靠性与稳健性")
table(["子集", "指标", "结果"], [
    ["calib-B（样本外）", "ECE", "0.0290 → 0.0230（T=0.854）"],
    ["calib-A（交叉检查）", "覆盖率 / 平均集合", "0.9346 / 1.27 类"],
    ["test", "覆盖率 / 空集 / Normal 覆盖", "0.9058 / 6.9% / 0.861"],
    ["test：高斯 σ=0.05", "acc / AUC", "0.619 / 0.905"],
    ["test：blur 2px / JPEG30", "acc", "0.869 / 0.857"],
    ["20 轮 vs 10 轮", "OOF AUC", "0.9854 vs 0.9845"],
    ["低 margin 敏感性", "四臂 ΔAUC", "≤0.0009"],
], [4.6, 4.6, 7.2])
para("MRER（相对错误率上升）= 12.64；σ=0.10 时 AUC 掉到 0.695，说明最强扰动下排序能力明显退化。",
     indent=0.74)

# ---------- 4 局限 ----------
h1("4  局限与边界")
bullet("无患者 ID，只能按图像哈希分组；类别与来源高度绑定（Viral 几乎全来自 Kaggle），跨来源泛化不可验证。")
bullet("test 已一次性消耗；之后任何由 test 触发的修改都视为测试集参与开发。")
bullet("消融能说明「用了哪块像素」，不能说明「学到了疾病征象」；CAM 是负结果，不能反证。")
bullet("P7 多任务、P8 正则尚未启动（按 W2 计划）；在来源与类别绑定的数据上，这些方法即使提指标也难以解释。")
table(["类别", "RSNA", "Kaggle 胸片", "来源未知"], [
    ["Normal", "993", "135", "122"],
    ["Lung_Opacity", "911", "0", "214"],
    ["Viral Pneumonia", "0", "913", "187"],
], [4.2, 3.4, 4.2, 4.2])
para("Viral 几乎没有 RSNA 来源、Lung_Opacity 几乎没有 Kaggle 来源：类别与来源近乎 1:1 绑定，"
     "因此跨来源验证在这个数据集内无法构造，任何「泛化」结论都只能是同分布内部结论。", indent=0.74)

# ---------- 5 剩余工作 ----------
h1("5  剩余工作：按三周方案对照")
para("三周方案把工作分成 W1 地基与基线、W2 方法证据、W3 决策层，第 4 周及以后才做研究级扩展。"
     "截至本次提交，W1 与 W3 已完成并复核；W2 与第 4 周起的扩展尚未执行。下表逐周列出目标、判据与状态。",
     indent=0.74)
table(["周", "目标", "关键任务", "周末判据", "状态"],
      [["W1", "地基与基线", "P0 环境、P1 体检、P2 来源检验、P3 三分集冻结、P4 缓存、P5 探针；"
                        "P6 5 折×3、calib 温度 T、异常粗头预实验",
        "D1–D5；探针 ≥ 0.85；dev macro-AUC ≥ 0.90、std ≤ 0.04", "已完成（异常头预实验未做）"],
       ["W2", "方法证据", "P7 多任务（异常头 + 肺野）、增强消融（RandAugment/FACT/MixStyle）",
        "至少一项正增益，否则回退单任务", "未开始"],
       ["W3", "决策层", "P9 集成 + Mondrian、test 单次、CAM/corruption、报告",
        "D6；CV 与 test 分栏 + 配对检验", "已完成"],
       ["第 4 周起", "研究扩展", "域内自监督对照、SAM 或证据深度学习、蒸馏 + ONNX 服务、来源分层复跑",
        "增量可信、CPU ≤ 50 ms、结论升级", "部分：来源分层已完成，其余未做"]],
      [1.4, 2.2, 7.4, 3.4, 1.8])
para("剩余任务的工时估算（按当前环境）：P7 多任务 2 天、增强消融 1 天、自监督对照 1.5 天、"
     "SAM/EDL 1.5 天、蒸馏 + ONNX + 服务 1 天、报告收尾 0.5 天、部署运行规则 0.5 天，合计约 8 个净工作日。",
     indent=0.74)
table(["顺序", "做什么", "为什么这个顺序"],
      [["1", "报告收尾 + 部署规则（1 天）", "不改结论，先把已交付内容收口，提交前必做"],
       ["2", "W2 多任务与增强消融（3 天）", "三周方案里唯一能改变「方法结论」的部分"],
       ["3", "蒸馏 + ONNX 服务（1 天）", "依赖 W2 的主配置；不做服务也可提交，但结论停在研究层"],
       ["4", "第 4 周研究扩展：自监督 / SAM / EDL（3 天）", "增量最不确定，放最后；负结果同样写进报告"],
       ["5", "外部验证（阻塞）", "三周方案不含外部数据；拿不到就始终保留「内部同分布」前缀"]],
      [1.2, 6.6, 8.4])
para("降级线：W2 若无正增益，回退单任务并把预算给 Mondrian 与配对检验，报告如实写「无增益」；"
     "时间不足时先砍第 4 周扩展，不砍 W2 的消融；任何情况下都不为了让数字好看而重开 test。", indent=0.74)

# ---------- 6 文件 ----------
h1("6  主要文件")
table(["文件", "内容"], [
    ["胸部X线三分类项目_进阶技术方案_v3.4.docx", "方案与执行偏差"],
    ["P6正式基线_结果与四项修正_v1.0.docx", "基线结果与统计口径"],
    ["校准、保形与遮挡机制实验_执行记录_v1.0.docx", "S1–S4 与稳健性"],
    ["输入消融与CAM对照表_v1.0.docx", "消融 vs CAM"],
    ["P9集成正式评估_v1.0.docx", "集成评估"],
    ["cxr-tri\\experiments\\", "OOF、权重、配置与 logits 哈希"],
], [8.6, 7.6])

para("复现入口：cxr-tri\\prep.py → formal_baseline.py → arms_same.py → calib_conformal.py → test_eval.py",
     size=8.5, color=GREY, before=6)

# ---------- 7 复现与审计 ----------
h1("7  复现与审计")
table(["对象", "位置 / 值"], [
    ["划分清单", "manifests\\frozen_v2\\{manifest_v2.csv, dev_folds_v2.csv, calib_v2.csv, test_v2.csv}"],
    ["基线配置哈希", "edbe64d8d7ea5cbf3f1cb4bee85bf82c61cf9291f8021de136239809bb4bd5bf"],
    ["基线 OOF", "experiments\\p6_formal\\oof_formal.csv（7,293 行 = 2,431×3）"],
    ["权重", "experiments\\p6_formal\\weights\\formal_r{0-2}_f{0-4}.pt（15 个）"],
    ["test logits 哈希", "1a54d51e2729d7cd8245dcb582b49d6145e4cc8c1ba5c7deb890635b7bad48b2"],
    ["校准/保形产物", "experiments\\calib_conformal\\{artifacts.json, report_S1S2.json}"],
], [3.6, 12.2])
para("随机种子 2026（划分、训练、bootstrap 一致）；calib/test 在开发阶段未参与选型；"
     "test 只评估过一次，结果写死在 test_eval.json，未再重跑。", indent=0.74)

# ---------- 附录 ----------
h1("附录 A  指标口径")
bullet("macro-AUC（OvR）：对每个类用连续概率算一对多 AUC，再取三类平均；不能对 argmax 之后的离散标签计算。")
bullet("MRER：相对错误率上升 = (错误率 − 干净错误率) / 干净错误率，本次干净错误率取 0.0132。")
bullet("保形覆盖：预测集合包含真实类的比例；空集表示集合为空，部署时回退到 argmax。")
bullet("配对 Δ：同一样本上两个模型的差值，用按簇重抽样的 bootstrap 给 CI；两独立 CI 重叠不能用来判定无差异。")

doc.save(OUT)
print("saved", OUT, os.path.getsize(OUT))