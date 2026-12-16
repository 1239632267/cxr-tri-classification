# -*- coding: utf-8 -*-
"""Build the v1.4 submission summary (DOCX); PDF is produced separately.

Content is aligned with 结题报告 v1.4 and 进阶技术方案 v3.8 (2026-12-15),
including the corrected robustness baseline and P7/P8/P13-P16 results.
"""
import os

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

from cxr_config import WS
OUT = os.path.join(WS, "胸部X线三分类_项目总结_提交版_v1.4.docx")

NAVY = RGBColor(0x1F, 0x38, 0x64)
GREY = RGBColor(0x59, 0x59, 0x59)
BODY = RGBColor(0x26, 0x26, 0x26)

doc = Document()
s = doc.sections[0]
s.page_width, s.page_height = Cm(21.0), Cm(29.7)
s.left_margin = s.right_margin = Cm(2.4)
s.top_margin = Cm(2.2)
s.bottom_margin = Cm(2.0)


def _cn(r, f="等线"):
    r.font.name = f
    r._element.rPr.rFonts.set(qn("w:eastAsia"), f)


def para(t="", size=10.5, color=BODY, before=0, after=5, indent=0.74,
         align=WD_ALIGN_PARAGRAPH.JUSTIFY, bold=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(before)
    pf.space_after = Pt(after)
    pf.line_spacing = 1.45
    if indent:
        pf.first_line_indent = Cm(indent)
    p.alignment = align
    r = p.add_run(t)
    r.font.size = Pt(size)
    r.font.bold = bold
    r.font.color.rgb = color
    _cn(r)


def h1(t):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(12)
    pf.space_after = Pt(4)
    pf.keep_with_next = True
    r = p.add_run(t)
    r.font.size = Pt(13.5)
    r.font.bold = True
    r.font.color.rgb = NAVY
    _cn(r, "微软雅黑")


def h2(t):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_before = Pt(7)
    pf.space_after = Pt(3)
    pf.keep_with_next = True
    r = p.add_run(t)
    r.font.size = Pt(11)
    r.font.bold = True
    r.font.color.rgb = NAVY
    _cn(r, "微软雅黑")


def bullet(t, size=9.5):
    p = doc.add_paragraph(style="List Bullet")
    pf = p.paragraph_format
    pf.space_before = Pt(0)
    pf.space_after = Pt(2)
    pf.line_spacing = 1.35
    pf.left_indent = Cm(0.85)
    pf.first_line_indent = Cm(-0.4)
    r = p.add_run(t)
    r.font.size = Pt(size)
    r.font.color.rgb = BODY
    _cn(r)


def shade(cell, fill):
    tcPr = cell._tc.get_or_add_tcPr()
    sh = OxmlElement("w:shd")
    sh.set(qn("w:val"), "clear")
    sh.set(qn("w:fill"), fill)
    tcPr.append(sh)


def table(headers, rows, widths, size=8.5):
    tot = sum(widths)
    if tot > 16.2:
        widths = [round(w * 16.2 / tot, 2) for w in widths]
    t = doc.add_table(rows=1, cols=len(headers))
    t.style = "Table Grid"
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = False
    for j, hd in enumerate(headers):
        c = t.rows[0].cells[j]
        c.width = Cm(widths[j])
        shade(c, "1F3864")
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(hd)
        r.font.size = Pt(size)
        r.font.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        _cn(r)
    for i, row in enumerate(rows):
        cells = t.add_row().cells
        for j, v in enumerate(row):
            cells[j].width = Cm(widths[j])
            if i % 2 == 1:
                shade(cells[j], "F4F6FA")
            p = cells[j].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if j else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(v))
            r.font.size = Pt(size)
            r.font.color.rgb = BODY
            _cn(r)
    para("", after=2)


# ---------- title block ----------
para("胸部 X 线三分类项目", size=10, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, before=6, after=2)
p = doc.add_paragraph()
p.alignment = WD_ALIGN_PARAGRAPH.CENTER
r = p.add_run("项目总结与后续计划")
r.font.size = Pt(22)
r.font.bold = True
r.font.color.rgb = NAVY
_cn(r, "微软雅黑")
para("正常 / 肺部阴影 / 病毒性肺炎三分类 · Lung X-Ray Image 3,475 张 · v1.4 · 2026-12-15",
     size=9, color=GREY, align=WD_ALIGN_PARAGRAPH.CENTER, after=8)

# ---------- 0 摘要 ----------
h1("0  摘要")
para("已完成从数据治理到可靠性评估的主线，并补做了 P7 多任务、P8 强正则化消融与 P13–P16 追加实验。"
     "正式基线 dev OOF macro-AUC 0.9845（三重复 0.9836–0.9855），test 单次 0.9851（95% CI 0.9771–0.9919）、"
     "accuracy 0.9154、ECE 0.0368；Mondrian 保形 test 覆盖 0.9058，3 模型集成 0.9876（配对 Δ +0.0031，不显著）。")
para("P7/P8 六臂相对单任务的 ΔAUC 95% CI 全部跨 0，未给出确认增益，主配置维持 P6 单任务，test/calib 未重评。"
     "追加实验的多项结果为负：自监督无相对增益，EDL 判别力略升但校准退化，蒸馏掉约 4 个 AUC 点换取 6.1 MB / 3.08 ms，"
     "来源分层给出按来源监控校准的口径。项目结论是「内部可信基线 + 显式捷径暴露 + 可复现记录」，不是临床可用的分类器。")

# ---------- 1 数据 ----------
h1("1  数据与划分")
para("原始 3,475 张（299×299）：Normal 1,250、Lung_Opacity 1,125、Viral 1,100。去重后 5 组类内重复，"
     "感知哈希发现 1 对跨类近重复（已隔离），最终 3,473 张。")
table(["集合", "总数", "Normal", "Lung_Opacity", "Viral", "用途"], [
    ["dev", "2,431", "874", "787", "770", "5 折×3 重复训练与选型"],
    ["calib", "522", "188", "169", "165", "温度缩放 + 保形"],
    ["test", "520", "187", "168", "165", "一次性最终评估"],
], [2.2, 2.0, 2.2, 2.8, 1.8, 5.2])
para("划分按 MD5 簇约束，跨集合 MD5、原始文件、pHash 违规均为 0。官方肺掩膜覆盖 dev 1,898 张（78.1%），"
     "分类别纳入率 86.4% / 77.4% / 69.4%——掩膜相关结论只代表该子集。")

# ---------- 2 方法 ----------
h1("2  方法")
bullet("基线：DenseNet121（ImageNet 预训练，160×160，标准化），AdamW 1e-4、10 轮、label smoothing 0.05，"
       "dev 5 折×3 重复共 15 个模型，不用外层验证折早停。")
bullet("可靠性：calib 分层切 A/B，A 拟合温度（T=0.854），B 拟合 Mondrian 分位数（α=0.10）；test 只评一次。")
bullet("机制：四臂输入消融（完整 / 仅肺野 / 仅边缘 / 仅掩膜几何）、推理期消融、遮挡训练、Grad-CAM 与删除曲线。")
bullet("补充：9 种 corruption（噪声/模糊/对比度/JPEG）、20 轮收敛、低 margin 敏感性、3 模型集成；"
       "P7 多任务（异常头、ROI、全量）与 P8 强正则化（RandAugment、FACT、MixStyle）均按 dev 5 折 rep0 执行。")
bullet("追加实验：域内自监督对照、EDL 不确定性、蒸馏 + ONNX 服务、来源分层；全部 dev OOF，test 封存。")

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
    ["稳健性（dev OOF，无增强）", "clean acc 0.9362；gauss σ=0.05 acc 0.6014 / AUC 0.886；最差 σ=0.10 0.3719 / 0.681；平均 MRER 2.36"],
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
para("Grad-CAM（160 输入、features.norm5）在同一批 1,898 张上重算：肺内能量 0.298（掩膜面积 0.255）、"
     "指向 0.270、删除曲线 0.6820 vs 随机 0.7023；旧值来自逐样本单张前向实现，已作废。"
     "定位失效，不能作为「看肺」证据；定位问题以输入消融为准。")

h2("3.3  P7/P8 消融（dev OOF，rep0 5 折，与单任务配对）")
table(["配置", "合并 OOF macro-AUC", "ΔAUC [95% CI]（p）"], [
    ["单任务（P6 rep0）", "0.9845", "—"],
    ["P7 + 异常二分类头", "0.9849", "+0.0004 [−0.0013, +0.0022]（0.652）"],
    ["P7 + ROI 裁剪", "0.9825", "−0.0021 [−0.0056, +0.0011]（0.209）"],
    ["P7 全量（ROI + 异常头 + 一致性 + 分割）", "0.9829", "−0.0017 [−0.0048, +0.0014]（0.268）"],
    ["P8 RandAugment", "0.9865", "+0.0020 [−0.0003, +0.0046]（0.105）"],
    ["P8 FACT（幅度插值，β=0.1）", "0.9840", "−0.0006 [−0.0028, +0.0018]（0.622）"],
    ["P8 MixStyle（denseblock2，p=0.3）", "0.9838", "−0.0007 [−0.0026, +0.0012]（0.474）"],
], [6.4, 4.0, 5.8])
para("P7/P8 六臂的 ΔAUC 95% CI 全部跨 0，无确认增益；P7 全量未超过单任务，P8 三种增强均未显著优于无增强。"
     "主配置维持 P6 单任务，test/calib 未重评。")
table(["配置", "clean accuracy", "最差 accuracy（gauss_0.10）", "平均 MRER"], [
    ["无增强（复用 P6 rep0）", "0.9362", "0.3719", "2.36"],
    ["RandAugment", "0.9424", "0.5956", "1.69"],
    ["FACT（幅度插值，β=0.1）", "0.9358", "0.3891", "2.40"],
    ["MixStyle（denseblock2，p=0.3）", "0.9362", "0.3427", "2.18"],
], [5.4, 3.2, 4.2, 3.0])
para("9 种 corruption 的均值；RandAugment、MixStyle 的 MRER 低于无增强，FACT 不低于无增强；仅横向比较，未做显著性检验。"
     "早期 15 模型 corruption 矩阵按 rep0 折号复用三套重复模型，样本在 rep1/rep2 上并非留出、clean 指标虚高，已作废；"
     "本表统一采用 P8 脚本同一 5 折 OOF 口径，旧产物留档但不引用。")

h2("3.4  追加实验 P13–P16")
table(["实验", "关键结果", "结论"], [
    ["域内自监督（NT-Xent）", "AUC 自监督 0.9647 / 随机 0.9294 / 有监督从零 0.9656", "显著好于随机，但不及同规模监督；不进入主线"],
    ["EDL 端到端", "AUC 0.9889（softmax 0.9845）；ECE 0.1222（softmax 0.0167）", "判别力略升、校准明显变差；不替换主路径"],
    ["蒸馏 + ONNX", "学生 0.9475（教师 0.9876）；6.1 MB；CPU 3.08 ms", "掉约 4 个 AUC 点；满足体积/延迟，未达 AUC 降幅验收线"],
    ["来源分层", "ECE rsna 0.0087 / kaggle 0.0405 / unknown 0.0248；rsna Normal/Opacity AUC 0.9603", "按来源监控校准的依据"],
], [3.4, 8.6, 6.2])
para("四项都来自本地脚本输出，未做二次挑选。严格说只有来源分层直接正向；其余为负结果或部分达标，"
     "上限由标签噪声与来源差异决定，继续加方法模块的边际收益已很低。")

# ---------- 4 局限 ----------
h1("4  局限与边界")
bullet("无患者 ID，只能按图像哈希分组；类别与来源高度绑定（Viral 几乎全来自 Kaggle），跨来源泛化不可验证。")
bullet("test 已一次性消耗；之后任何由 test 触发的修改都视为测试集参与开发。")
bullet("消融能说明「用了哪块像素」，不能说明「学到了疾病征象」；CAM 是负结果，不能反证。")
bullet("P7/P8 均未超过单任务基线；这约束了「加模块即增益」的说法，但不等于多任务/增强在其他数据上无效。")
table(["类别", "RSNA", "Kaggle 胸片", "来源未知"], [
    ["Normal", "993", "135", "122"],
    ["Lung_Opacity", "911", "0", "214"],
    ["Viral Pneumonia", "0", "913", "187"],
], [4.2, 3.4, 4.2, 4.2])
para("Viral 几乎没有 RSNA 来源、Lung_Opacity 几乎没有 Kaggle 来源：类别与来源近乎 1:1 绑定，"
     "因此跨来源验证在这个数据集内无法构造，任何「泛化」结论都只能是同分布内部结论。")

# ---------- 5 剩余工作 ----------
h1("5  当前状态与剩余工作")
para("对照三周方案与第 4 周扩展：W1/W3、W2（P7/P8）以及第 4 周四项扩展均已执行；多项给出负结果。"
     "截至 v1.4，仍剩余以下事项：")
table(["项目", "状态", "说明"], [
    ["外部独立队列验证", "阻塞", "无外部数据；类别与来源近 1:1 绑定，当前只能做同分布与按来源分层"],
    ["部署服务与前端", "部分", "有 serve_predict.py 的 HTTP /predict 原型（Python 标准库）；无生产级封装、无前端"],
    ["标注质量复核", "未做", "没有第三方双人复核与 κ；标签正确性只能沿用原数据"],
    ["一键复现", "部分", "无 git 仓库/README/一键脚本；需按脚本顺序手工运行（见 §7）"],
    ["蒸馏部署验收", "未达", "AUC 0.9475 vs 教师 0.9876，掉约 4 点，不满足 ≤0.5 点验收线"],
], [3.4, 1.8, 13.0])
para("建议的处理顺序：① 外部数据与患者级验证（最大外部效度瓶颈，阻塞）；② 标签复核与 κ；"
     "③ 如需交付服务，再封装 FastAPI/前端并接入 §8 的运行规则；④ 补齐 README 与一键脚本；"
     "⑤ 蒸馏如用于部署，需重训达标或明确按降级方案处理。任何情况下都不为了让数字好看而重开 test。")

# ---------- 6 文件 ----------
h1("6  主要文件")
table(["文件", "内容"], [
    ["胸部X线三分类项目_进阶技术方案_v3.8.docx", "方案、协议与执行偏差（含 16.6 P7/P8、16.7 关键图）"],
    ["胸部X线三分类项目_结题报告_v1.4.docx", "主线、P7/P8、P13–P16 与结论边界"],
    ["胸部X线三分类_项目自检报告_v1.1.docx", "v1.1 自动核对结果与范围限制"],
    ["胸部X线三分类_项目总结_提交版_v1.4.docx", "本文件（提交版摘要）"],
    ["P6正式基线_结果与四项修正_v1.0.docx", "基线结果与统计口径"],
    ["校准、保形与遮挡机制实验_执行记录_v1.0.docx", "S1–S4 与稳健性"],
    ["机制补充分析_Grad-CAM与删除曲线_v1.1.docx", "CAM 批量重算与更正"],
    ["胸部X线三分类_来源异质性专项报告_v1.1.docx", "来源分层与校准"],
    ["审计整改记录_来源匹配与同样本对照_v1.0.docx", "来源字段与同样本对照整改"],
    ["Grad-CAM分辨率与特征层对照_320+denseblock3_v1.0.docx", "320/block3 对照"],
    ["追加实验记录_v1.0.docx", "P13–P16 追加实验"],
    ["四周方案第5-6周执行记录_v1.0.docx", "第 5–6 周执行记录"],
    ["cxr-tri\\experiments\\", "OOF、权重、配置、图与 logits 哈希"],
], [9.6, 6.6])

para("复现入口：cxr-tri\\prep.py → formal_baseline.py → arms_same.py → calib_conformal.py → test_eval.py；"
     "补充脚本 p7_multitask.py、p8_regularization.py、ssl_contrast.py / ssl_probe.py、edl_train.py、"
     "distill_onnx.py / distill_finish.py、source_strat.py；自检 selfcheck.py。",
     size=8.5, color=GREY, before=6)

# ---------- 7 复现与审计 ----------
h1("7  复现与审计")
table(["对象", "位置 / 值"], [
    ["划分清单", "manifests\\frozen_v2\\{manifest_v2.csv, dev_folds_v2.csv, calib_v2.csv, test_v2.csv}"],
    ["基线配置哈希", "edbe64d8d7ea5cbf3f1cb4bee85bf82c61cf9291f8021de136239809bb4bd5bf"],
    ["基线 OOF", "experiments\\p6_formal\\oof_formal.csv（7,293 行 = 2,431×3）"],
    ["权重", "experiments\\p6_formal\\weights\\formal_r{0-2}_f{0-4}.pt（15 个）"],
    ["test logits 哈希", "1a54d51e2729d7cd8245dcb582b49d6145e4cc8c1ba5c7deb890635b7bad48b2"],
    ["校准/保形产物", "experiments\\calib_conformal\\{artifacts.json, report_S1S2.json, test_eval.json}"],
    ["P7/P8 产物", "experiments\\p7\\summary.json；experiments\\p8\\{summary.json, corruption.json}"],
    ["稳健性旧矩阵", "experiments\\robustness\\corruption.json（已作废，见同目录 SUPERSEDED.md）"],
    ["追加实验产物", "experiments\\{ssl, edl, distill}\\；experiments\\source_strat.json"],
    ["自检", "cxr-tri\\selfcheck.py → cxr-tri\\selfcheck.json；项目自检报告 v1.1"],
], [3.6, 12.2])
para("随机种子 2026（划分、训练、bootstrap 一致）；calib/test 在开发阶段未参与选型；test 只评估过一次，"
     "结果写死在 test_eval.json，未再重跑。稳健性以 P8 none 臂（dev 5 折 rep0 OOF）为现行口径；"
     "旧 15 模型矩阵因跨重复折映射错位已作废。", indent=0.74)

# ---------- 附录 ----------
h1("附录 A  指标口径")
bullet("macro-AUC（OvR）：对每个类用连续概率算一对多 AUC，再取三类平均；不能对 argmax 之后的离散标签计算。")
bullet("MRER：相对错误率上升 = (错误率 − 干净错误率) / 干净错误率；本次干净错误率取 0.0638（P8 none 臂 clean acc 0.9362）。")
bullet("保形覆盖：预测集合包含真实类的比例；空集表示集合为空，部署时按 §8 规则回退并显式标记。")
bullet("配对 Δ：同一样本上两个模型的差值，用按簇重抽样的 bootstrap 给 CI；两独立 CI 重叠不能用来判定无差异。")

doc.save(OUT)
print("saved", OUT, os.path.getsize(OUT))
