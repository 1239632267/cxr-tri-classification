# -*- coding: utf-8 -*-
"""Build the submission-ready summary report (all completed work)."""
import os

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from cxr_config import WS
OUT = os.path.join(WS, "胸部X线三分类项目_总结报告_提交版_v1.0.docx")

NAVY = RGBColor(0x1F, 0x38, 0x64); BLUE = RGBColor(0x2E, 0x74, 0xB5)
GREY = RGBColor(0x59, 0x59, 0x59); BODY = RGBColor(0x26, 0x26, 0x26)
RED = RGBColor(0xB0, 0x30, 0x2E); GREEN = RGBColor(0x1E, 0x6B, 0x3A)

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
sec.left_margin = sec.right_margin = Cm(2.4)
sec.top_margin = Cm(2.4); sec.bottom_margin = Cm(2.2)

# ---- page header / footer ----
hp = sec.header.paragraphs[0]
hp.alignment = WD_ALIGN_PARAGRAPH.CENTER
hr = hp.add_run("胸部 X 线三分类项目 · 总结报告（提交版）")
hr.font.size = Pt(8); hr.font.color.rgb = GREY; hr.font.name = "等线"
hr._element.rPr.rFonts.set(qn("w:eastAsia"), "等线")

fp = sec.footer.paragraphs[0]; fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = fp.add_run(); r.font.size = Pt(8); r.font.color.rgb = GREY; r.font.name = "等线"
fld = OxmlElement("w:fldSimple"); fld.set(qn("w:instr"), "PAGE")
r2 = OxmlElement("w:r"); t = OxmlElement("w:t"); t.text = "1"; r2.append(t); fld.append(r2)
fp._p.append(fld)
run = fp.add_run(" / 共 1 版"); run.font.size = Pt(8); run.font.color.rgb = GREY


def _cn(r, f="等线"):
    r.font.name = f; r._element.rPr.rFonts.set(qn("w:eastAsia"), f)


def para(t="", size=10.5, color=BODY, before=0, after=5, indent=0.74,
         align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(before); pf.space_after = Pt(after); pf.line_spacing = 1.45
    if indent:
        pf.first_line_indent = Cm(indent)
    p.alignment = align
    if t:
        r = p.add_run(t); r.font.size = Pt(size); r.font.bold = bold
        r.font.color.rgb = color; _cn(r)


def h1(t):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(14); pf.space_after = Pt(6); pf.keep_with_next = True
    r = p.add_run(t); r.font.size = Pt(14.5); r.font.bold = True
    r.font.color.rgb = NAVY; _cn(r, "微软雅黑")


def h2(t):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(9); pf.space_after = Pt(4); pf.keep_with_next = True
    r = p.add_run(t); r.font.size = Pt(11.5); r.font.bold = True
    r.font.color.rgb = NAVY; _cn(r, "微软雅黑")


def bullet(t, size=10.5):
    p = doc.add_paragraph(style="List Bullet"); pf = p.paragraph_format
    pf.space_before = Pt(0); pf.space_after = Pt(3); pf.line_spacing = 1.4
    pf.left_indent = Cm(0.9); pf.first_line_indent = Cm(-0.45)
    r = p.add_run(t); r.font.size = Pt(size); r.font.color.rgb = BODY; _cn(r)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr(); sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear"); sh.set(qn("w:fill"), fill); tcPr.append(sh)


def caption(t):
    p = doc.add_paragraph(); pf = p.paragraph_format
    pf.space_before = Pt(6); pf.space_after = Pt(3); pf.keep_with_next = True
    r = p.add_run(t); r.font.size = Pt(8.5); r.font.bold = True
    r.font.color.rgb = GREY; _cn(r)


def table(headers, rows, widths, size=8.5, center_from=1):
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
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j >= center_from else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(v)); r.font.size = Pt(size); r.font.color.rgb = BODY; _cn(r)
    return t


# ================= cover =================
for _ in range(3):
    doc.add_paragraph()
para("胸部 X 线三分类项目", size=12, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, after=6)
p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("总 结 报 告"); r.font.size = Pt(30); r.font.bold = True; r.font.color.rgb = NAVY
_cn(r, "微软雅黑")
para("提交版 · 2026 年 12 月", size=12, color=BLUE, before=10, after=30,
     align=WD_ALIGN_PARAGRAPH.CENTER)
caption("")
para("正常 / 肺部阴影 / 病毒性肺炎三分类", size=11, color=BODY, align=WD_ALIGN_PARAGRAPH.CENTER, after=2)
para("数据：Lung X-Ray Image（3,475 张，299×299）· 本报告只使用该数据集及其同源官方掩膜", size=9,
     color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, after=18)
table(["项目", "内容"], [
    ["报告版本", "v1.0（提交版）"],
    ["数据边界", "仅使用给定数据集，不引入外部图像、外部验证集或外部分割数据"],
    ["评估口径", "dev 5 折×3 重复；calib 用于校准与保形；test 仅一次，已消耗"],
    ["一句话结论", "内部可稳定区分三类；模型依赖肺外纹理与全局结构；0.98 不等于临床泛化"],
], [3.2, 13.0], size=8.5, center_from=1)
doc.add_page_break()

# ================= 0 摘要 =================
h1("0  摘要")
para("本报告汇总胸部 X 线三分类项目已完成的全部工作：数据处理与审计、正式基线、输入消融与遮挡实验、"
     "温度校准与 Mondrian 保形预测、冻结后的一次性 test 评估、稳健性补测、集成评估，以及 Grad-CAM 机制的负结果。")
para("核心数字：正式基线 5 折×3 重复（15 个模型）在 dev 上的合并 OOF macro-AUC 为 0.9845；"
     "温度缩放后 test 单次评估 macro-AUC 0.9851（簇 bootstrap 95% CI 0.9771–0.9919）；"
     "Mondrian 保形在 test 上的经验覆盖率为 0.9058（名义 0.90），平均预测集合 1.22 类。")
para("同等重要的三点限定：① 类别与来源在本数据中高度绑定，0.98 有一部分来自库内捷径；"
     "② 遮挡与消融显示模型使用了肺外纹理，Grad-CAM 在本模型上定位失效，不能作为「看肺」的证据；"
     "③ 结论只适用于内部同分布，不构成临床泛化声明。")
para("全部结果均有可复现的脚本与产物，清单见第 7 节。", color=BODY)

# ================= 1 概述 =================
h1("1  项目概述")
h2("1.1  目标与边界")
para("目标：在给定数据上完成三分类（Normal / Lung_Opacity / Viral Pneumonia）的基线建模、可靠性评估与机制核查，"
     "形成可复核、可复现的实验记录，而不是追求单点指标。")
para("边界：只使用 C:\\Users\\12396\\Downloads\\archive 下的 3,475 张图像，以及与其同源的官方肺掩膜与 metadata；"
     "不引入外部图像、不训练外部分割器、不做外部验证集。因此所有结论都是「内部同分布 + 来源分层」的结论。")
h2("1.2  数据")
caption("表 1  数据构成（原始 3,475 张；去掉 2 张跨类近重复后 3,473 张）")
table(["类别", "原始数量", "占比", "主要来源"], [
    ["Normal", "1,250", "36.0%", "RSNA 993 + Kaggle 135 + 未知 122"],
    ["Lung_Opacity", "1,125", "32.4%", "RSNA 911 + 未知 214"],
    ["Viral Pneumonia", "1,100", "31.7%", "Kaggle 913 + 未知 187"],
    ["合计", "3,475", "100%", "RSNA 1,904 / Kaggle 1,048 / 未知 523"],
], [3.6, 2.8, 2.4, 7.4])
para("所有图像 299×299、RGB JPEG；文件名为纯数字，无患者 ID、无官方划分、无采集站点字段。"
     "来源经感知哈希回溯到原始库（COVID-19 Radiography Database 的公开镜像）后得到。")

# ================= 2 数据治理 =================
h1("2  数据治理与划分")
h2("2.1  去重与近重复")
para("完全重复 5 组（类内，跨类 0），按 MD5 绑定为同一簇；感知哈希（DCT pHash，汉明 ≤4）近重复 5 对，全部类内。"
     "另有 1 对跨类 pHash≤4 的图像，按保守原则两张全部隔离，不进入任何集合。")
para("原始库回溯时出现一对多匹配：2,952 条链接对应 2,661 个原始文件，206 组歧义、287 条链接无法唯一确定来源。"
     "处理方式：保留相关系数最高者，其余降级为「来源未知」但保留图像；歧义组的中位 margin 为 0.0884，margin<0.01 的 18 组、<0.05 的 55 组已记录。")
h2("2.2  划分")
caption("表 2  三分集划分（按类别分层，测试集封存至模型冻结）")
table(["集合", "样本数", "Normal", "Lung_Opacity", "Viral", "用途"], [
    ["dev", "2,431", "874", "787", "770", "5 折×3 重复训练与选型"],
    ["calib", "522", "188", "169", "165", "温度缩放 + Mondrian 保形"],
    ["test", "520", "187", "168", "165", "一次性最终评估"],
    ["合计", "3,473", "1,249", "1,124", "1,100", "—"],
], [2.4, 2.0, 2.2, 2.8, 1.8, 4.4])
para("划分只用 MD5 簇约束（同簇不跨集合）；跨集合 MD5、原始文件、pHash 违规均为 0。Mask 覆盖 dev 1,898 张（78.1%），"
     "分类别纳入率 Normal 86.4% / Lung_Opacity 77.4% / Viral 69.4%，因此「掩膜子集」相关结论不能直接外推到全量 dev。")

# ================= 3 方法 =================
h1("3  方法与实验设计")
h2("3.1  正式基线协议")
para("DenseNet121（ImageNet 预训练，输入 160×160，ImageNet 均值方差标准化），AdamW lr=1e-4、weight decay 1e-4、"
     "cosine 调度、batch 64、10 轮、label smoothing 0.05、随机水平翻转；dev 上 5 折×3 重复，共 15 个模型；"
     "不使用正在报告的外层验证折做早停，也不使用 test 选任何超参。每次运行保存配置哈希、OOF 概率与 15 个权重。")
h2("3.2  对照与机制实验")
bullet("四臂同基准：同一 1,898 张掩膜子集、同一折、同一种子基数，只改输入——完整图 / 仅肺野 / 仅边缘环 / 仅二值掩膜几何。")
bullet("推理期消融：用完整图权重，分别输入原图、外圈置零、掩膜内置零，测 macro-AUC。")
bullet("遮挡训练：训练时每样本以 0.5 概率把肺掩膜外置零，评估三种输入（原图 / 仅肺野 / 仅肺外）。")
bullet("校准与保形：calib 按类分层固定切 A=260（拟合温度）与 B=262（拟合分位数）；Mondrian 按类取顺序统计量，α=0.10。")
bullet("稳健性：高斯噪声、模糊、对比度、JPEG 压缩四族 corruption；20 轮收敛检查；低 margin 敏感性分析。")
bullet("集成：每个样本只平均 3 个从未训练过它的模型（3 个重复各一个），避免把见过该图的模型混进集成。")
bullet("CAM：预测类 Grad-CAM + 8×8 删除曲线；因首版维度错误，已重跑，结果按负结果处理。")

# ================= 4 结果 =================
h1("4  结果")
h2("4.1  正式基线")
caption("表 3  正式基线（dev，5 折×3 重复×10 轮，15 个模型）")
table(["指标", "值", "说明"], [
    ["合并 OOF macro-AUC", "0.9845", "三次重复 0.9836 / 0.9845 / 0.9855"],
    ["折间均值 ± 标准差", "0.9846 ± 0.0046", "逐折 0.9777–0.9920"],
    ["合并 OOF macro-F1", "0.9398", "—"],
    ["分类别召回", "0.9165 / 0.9060 / 0.9896", "Normal / Opacity / Viral"],
    ["主要混淆", "Normal↔Opacity", "混淆矩阵 [[801,60,13],[74,713,0],[8,0,762]]"],
], [4.6, 5.0, 6.6])
para("线性探针（冻结特征）基线为 0.9715，说明大部分可分离性在浅层特征中已存在；这既说明任务不难，也提示结论容易被「容易的线索」主导。")

h2("4.2  输入消融与遮挡")
caption("表 4  四臂与推理期消融（n=1,898）")
table(["配置", "输入", "macro-AUC", "ΔAUC"], [
    ["完整图", "原图", "0.9845", "—"],
    ["仅肺野", "掩膜外置零", "0.9808", "-0.0037"],
    ["仅边缘", "中心置零，留 20px 环", "0.9493", "-0.0352"],
    ["仅掩膜几何", "二值掩膜", "0.9523", "-0.0322"],
    ["推理·原图", "完整图权重", "0.9842", "—"],
    ["推理·去边缘", "外圈置零", "0.8396", "-0.1446"],
    ["推理·肺野限定", "掩膜内置零", "0.5653", "-0.4189"],
], [3.4, 5.0, 3.0, 3.0])
para("配对簇 bootstrap：完整图相对「仅边缘」+0.0357 [0.0288, 0.0424]、相对「仅掩膜几何」+0.0334 [0.0269, 0.0397]、相对「仅肺野」+0.0039 [0.0008, 0.0071]。")
caption("表 5  遮挡训练（每臂 1,898 张，5 折，10 轮）")
table(["训练方式", "原图", "仅肺野输入", "仅肺外输入"], [
    ["对照（不遮挡）", "0.9829", "0.5817", "0.8302"],
    ["训练时随机遮挡肺外", "0.9842", "0.9804", "0.9161"],
], [5.0, 3.4, 3.4, 3.4])
para("读法：遮挡训练对原图无代价（+0.0013），但「仅肺外」反而升到 0.9161（+0.0859）——肺外依赖没有消除，只是被训练分布改变了。"
     "「仅肺野」的大幅回升混有分布内效应（训练时见过掩膜外置零的输入），不能读成「学会看肺」。")

h2("4.3  校准、保形与冻结后的 test 评估")
caption("表 6  S1/S2/S3 结果")
table(["阶段", "关键量", "值"], [
    ["S1 温度缩放", "T", "0.853888"],
    ["S1 校准效果", "ECE（calib 样本外）", "0.0290 → 0.0230"],
    ["S2 Mondrian 分位数", "q（三类）", "0.990877 / 0.990437 / 0.989623"],
    ["S2 子集覆盖（A）", "覆盖率 / 平均集合", "0.9346 / 1.2731"],
    ["S3 test 一次评估", "macro-AUC（CI）", "0.9851（0.9771–0.9919）"],
    ["S3 test", "accuracy / macro-F1", "0.9154 / 0.9173"],
    ["S3 test", "分类别召回", "0.893 / 0.881 / 0.976"],
    ["S3 test", "ECE", "0.0368"],
    ["S3 test", "保形覆盖率 / 集合大小", "0.9058 / 1.2231"],
    ["S3 test", "空集率 / 单例率", "0.0692 / 0.6385"],
], [4.6, 5.6, 6.0])
para("test logits 的 sha256 为 1a54d51e…48b2，已写入执行记录，保证「只评估一次」可追溯。正常类覆盖率 0.861 低于其余两类，"
     "运行规则建议为「空集回退 argmax」，但该规则不改变已冻结的结果。")

h2("4.4  稳健性与收敛")
caption("表 7  稳健性补测")
table(["扰动", "accuracy", "macro-AUC", "备注"], [
    ["clean", "0.9868", "—", "基准"],
    ["高斯噪声 σ=0.05", "0.6187", "0.9047", "排序不变、概率严重失真"],
    ["高斯噪声 σ=0.10", "0.3821", "0.6947", "接近失效"],
    ["模糊（半径 2）", "0.8688", "—", "可接受"],
    ["JPEG 质量 30", "0.8568", "—", "可接受"],
], [4.2, 3.0, 3.2, 5.8])
para("平均相对错误率上升（MRER，以 clean 错误率 0.0132 为分母）为 12.64；20 轮收敛检查 OOF 0.9854（10 轮 0.9845），"
     "说明 10 轮不是瓶颈；剔除 margin<0.01 链接后四臂 AUC 变化均 ≤0.0009。")

h2("4.5  集成")
caption("表 8  dev OOF 集成（每样本平均 3 个未训练过它的模型）")
table(["配置", "macro-AUC", "95% CI"], [
    ["单模型 rep0", "0.9845", "—"],
    ["3 重复集成", "0.9876", "0.9840–0.9907"],
    ["配对 ΔAUC", "+0.0031", "-0.0023 ~ +0.0086"],
], [6.0, 4.0, 6.0])
para("集成方向为正但不显著：单模型已接近这批数据的天花板，剩余错误集中在 Normal↔Opacity 的系统性混淆；"
     "且每个样本只有 3 个从未见过它的模型，多样性不足。对外数字仍以 test 0.9851 为准。")

h2("4.6  机制（负结果）")
caption("表 9  Grad-CAM 与删除曲线（同一 1,898 张）")
table(["指标", "实测", "随机参照", "判读"], [
    ["CAM 能量在肺掩膜内", "0.298", "0.255（面积）", "仅高 4.3 个百分点"],
    ["CAM 能量在边框环", "0.314", "0.438（面积）", "低于面积比例"],
    ["指向命中率", "0.270", "0.255", "无优势"],
    ["删除曲线 AUC", "0.4602", "0.4554", "无差异"],
], [5.4, 2.6, 4.2, 4.0])
para("补充诊断：150 张抽样中 CAM 峰值 86% 落在 5×5 网格中央列（纵隔），前 5 格仅占 0.38 能量；掩膜对齐本身无误"
     "（200 张中 99% 掩膜内灰度更低）。结论：Grad-CAM 在本模型上定位失效，不能作为「看肺」证据；定位问题以输入消融为准。")

# ================= 5 局限 =================
h1("5  局限与结论边界")
bullet("数据层面：无患者 ID，只能按图像哈希分组；类别与来源高度绑定（Viral 几乎全来自 Kaggle、Opacity 全来自 RSNA），"
       "「跨来源泛化」不可验证，只能做「来源分层」描述。")
bullet("评估层面：test 已一次性消耗，之后任何由 test 触发的修改都视为测试集参与开发；本报告的后续结论都基于 dev/calib。")
bullet("机制层面：输入消融能说明「模型用了哪块像素」，不能说明「模型学到了疾病征象」；CAM 方法本身在本模型上失效，不能反证。")
bullet("方法层面：P7 多任务与 P8 正则按原定决策未启动；在来源与类别绑定的数据上，这些方法即使提升指标也难以解释。")

# ================= 6 结论 =================
h1("6  结论与建议")
para("结论一（可用）：在这批数据内部，三分类可被稳定区分——dev OOF 0.9845，test 单次 0.9851 [0.977, 0.992]，"
     "校准与保形有经验覆盖（0.906），15 个模型与 OOF 记录可复现。")
para("结论二（必须同时报告）：模型使用了肺外纹理与全局结构——仅肺外输入 0.9493、推理期去边缘掉 0.1446、"
     "遮挡训练后仅肺外仍 0.9161；因此 0.98 不能解读为「学到了肺炎征象」。")
para("结论三（可提交的限定）：本项目的成果是一套「可信的内部基线 + 显式的捷径暴露 + 可复核的实验记录」，"
     "不是临床可用的分类器。若要在真实场景使用，下一步需要独立机构的外部数据与前瞻评估。")

# ================= 7 交付物 =================
h1("7  交付物与复现")
caption("表 10  主要交付物")
table(["类别", "文件", "说明"], [
    ["方案", "胸部X线三分类项目_进阶技术方案_v3.4.docx", "四周主线 + 实际执行偏差"],
    ["报告", "胸部X线三分类项目_结题报告_v1.0.docx", "早期结题稿"],
    ["报告", "胸部X线三分类项目_总结报告_提交版_v1.0.docx", "本文件"],
    ["结果", "P6正式基线_结果与四项修正_v1.0.docx", "正式基线 + 统计口径"],
    ["结果", "P9集成正式评估_v1.0.docx", "集成不显著"],
    ["结果", "校准、保形与遮挡机制实验_执行记录_v1.0.docx", "S1–S4 与稳健性"],
    ["结果", "输入消融与CAM对照表_v1.0.docx", "消融 vs CAM 单一口径"],
    ["数据", "cxr-tri\\manifests\\frozen_v2\\", "划分、来源、链接审计"],
    ["代码", "cxr-tri\\*.py", "预处理、基线、四臂、遮挡、校准、评估"],
], [2.4, 8.4, 5.4])
para("复现入口：cxr-tri\\prep.py → formal_baseline.py → arms_same.py → calib_conformal.py → test_eval.py；"
     "所有 OOF、权重、配置哈希与 logits 哈希均在 cxr-tri\\experiments 下，按目录名可对应到本报告的表号。", size=9)

doc.save(OUT)
print("saved", OUT, os.path.getsize(OUT))