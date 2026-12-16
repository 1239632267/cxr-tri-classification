# -*- coding: utf-8 -*-
"""技术方案 v3.7：去掉全部方案名与按周排期，统一为单一方案（v2 修正版）。"""
import re
from docx import Document
from docx.shared import Cm
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

from cxr_config import WS
SRC = WS + r"\胸部X线三分类项目_进阶技术方案_v3.6.docx"
OUT = WS + r"\胸部X线三分类项目_进阶技术方案_v3.7.docx"

d = Document(SRC)


def set_text(p, s):
    """清空段落所有内容（保留 pPr），写入单一 run。"""
    pPr = p._p.pPr
    rPr = None
    for r in p._p.findall(qn('w:r')):
        if rPr is None and r.find(qn('w:rPr')) is not None:
            rPr = r.find(qn('w:rPr'))
    for child in list(p._p):
        if child is pPr:
            continue
        p._p.remove(child)
    run = OxmlElement('w:r')
    if rPr is not None:
        run.append(rPr.__deepcopy__(True))
    t = OxmlElement('w:t')
    t.set(qn('xml:space'), 'preserve')
    t.text = s
    run.append(t)
    p._p.append(run)


def cell_set(c, s):
    ps = c.paragraphs
    for p in ps[1:]:
        p._p.getparent().remove(p._p)
    set_text(ps[0], s)


def delete_para(p):
    p._p.getparent().remove(p._p)


# ---------- 1. 精确改写 ----------
exact = {
    "13.1  三周范围（L1-light）": "13.1  交付范围",
    "13.3  三周必须交付的数字": "13.2  必须交付的数字",
    "15.1  三周主线（L1-light）": "15.1  主线条目",
    "表 15-1  三周主线验收线": "表 15-1  主线验收线",
    "15.2  研究级扩展（L2，第 4 周起）": "15.2  扩展条目",
    "16.5  W5–W6 追加实验（P13–P16）": "16.5  追加实验（P13–P16）",
    "表 16-1  W5–W6 追加实验（P13–P16）": "表 16-1  追加实验（P13–P16）",
    "表 0-2  复杂度分层（默认按 L1 执行，L2 项按周增量加入）": "表 0-2  范围分层（默认配置，扩展项按需加入）",
    "表 3-2  验收标准（分级：L0 只要求前三行达标）": "表 3-2  验收标准（分级：最小集只要求前三行达标）",
}

prefix = {
    "v3.6 变更": "v3.7 变更（相对 v3.6）：取消全部方案名与按周排期，全书只保留一个完整方案——方法、协议、验收与执行结果统一按「本项目方案」表述，原按周命名的计划名不再出现。v3.6 变更：回写 P13–P16 追加实验编号与结果（见 16.5）。",
    "13  三周主线方案与后续扩展": "13  实施方案与交付范围",
    "15  验收标准    三周主线": "15  验收标准    主线条目 / 扩展条目与报告规范",
    "6  总流程（十二步）": "6  总流程（十二步）    全景图、逐步说明、六个决策门",
    "若只做 L0": "若只做最小集：P0–P4 + P6 + 温度缩放的极简内核，约 20 个净工作日（即第 13 章的最简交付）。这也是「先不做项目、只评估可行性」所需的最小动作集——先拿到可信的基线数字，再决定要不要投入后面的扩展。",
    "三周方案 = 地基与基线": "本项目方案 = 地基与基线 + 方法证据 + 决策层，三块内容按顺序推进；方法证据只做两件事：让「多任务/强增强有没有用」有对照数字，以及确定主配置。集成、Mondrian 保形、test 单次评估与报告放在决策层。",
    "7.3  域内自监督": "7.3  域内自监督（扩展项，可选）",
    "并行安排": None,
    "本章回写三周主线": "本章回写本项目方案的实际执行结果。所有数字来自 frozen_v2 划分与已冻结的 15 个正式基线模型；test 已在 S3 一次性消耗，本章不再触碰。追加实验 P13–P16 见 16.5。",
    "三周主线（P0–P12）完成后": "主线（P0–P12）完成后，另行追加了四项实验，编号 P13–P16，协议与主线一致：dev 2,431 张、rep0 五折、固定轮数、test 封存。它们回答的是「还有没有便宜的正向收益」，不是主线交付项。",
}

for p in d.paragraphs:
    t = p.text.strip()
    if not t:
        continue
    if t in exact:
        set_text(p, exact[t])
        continue
    for k, v in prefix.items():
        if t.startswith(k):
            if v is not None:
                set_text(p, v)
            break

# ---------- 2. 删除 6.5 一节 ----------
for p in list(d.paragraphs):
    if p.text.strip().startswith("6.5  一周极限链路"):
        cur = p._p.getnext()
        dels = [p._p]
        while cur is not None:
            txt = ''.join(cur.itertext()).strip()
            if txt.startswith("6.6 "):
                break
            dels.append(cur)
            cur = cur.getnext()
        for e in dels:
            e.getparent().remove(e)
        break

# 6.6 → 6.5
for p in d.paragraphs:
    if p.text.strip().startswith("6.6  产物目录结构"):
        set_text(p, "6.5  产物目录结构")
        break

# ---------- 3. 删除 13.2 周计划（标题 + 表 + 并行段） ----------
for p in list(d.paragraphs):
    if p.text.strip().startswith("13.2  周计划"):
        hp = p._p
        cur = hp.getnext()
        dels = []
        while cur is not None:
            txt = ''.join(cur.itertext()).strip()
            if txt.startswith("13.2  必须交付") or txt.startswith("13.4 "):
                break
            dels.append(cur)
            cur = cur.getnext()
        for e in dels:
            e.getparent().remove(e)
        hp.getparent().remove(hp)
        break

# ---------- 4. 删除 13.4 / 13.5 两节 ----------
removing = False
for p in list(d.paragraphs):
    t = p.text.strip()
    if t.startswith("13.4  第 4 周及以后") or t.startswith("13.5  降级开关"):
        removing = True
        delete_para(p)
        continue
    if removing:
        if t.startswith("14  "):
            removing = False
            continue
        delete_para(p)

# ---------- 5. 删除第 3 周末状态表 ----------
for tb in list(d.tables):
    if tb.rows[0].cells[0].text.strip() == "第 3 周末状态":
        tb._tbl.getparent().remove(tb._tbl)

# ---------- 6. 表 0-2：删「周期」列 ----------
t2 = d.tables[2]
grid = t2._tbl.tblGrid
cols = grid.findall(qn('w:gridCol'))
if len(cols) == 5:
    grid.remove(cols[2])
    for row in t2.rows:
        tcs = row._tr.findall(qn('w:tc'))
        row._tr.remove(tcs[2])
    widths = [Cm(2.6), Cm(6.4), Cm(3.2), Cm(4.0)]
    for row in t2.rows:
        for tc, w in zip(row._tr.findall(qn('w:tc')), widths):
            tcPr = tc.find(qn('w:tcPr'))
            if tcPr is None:
                tcPr = OxmlElement('w:tcPr')
                tc.insert(0, tcPr)
            for old in tcPr.findall(qn('w:tcW')):
                tcPr.remove(old)
            tcW = OxmlElement('w:tcW')
            tcW.set(qn('w:w'), str(int(w.twips)))
            tcW.set(qn('w:type'), 'dxa')
            tcPr.append(tcW)

# ---------- 7. 表格单元格改写 ----------
cell_fix = [
    ("L0 一周 / L1 三周 / L2 三周 + 扩展", "最小集 / 默认配置 / 扩展项"),
    ("裁掉四周 5%–10%", "裁掉边框 5%–10%"),
    ("dev macro-AUC ≥ 0.88 才进 W2", "dev macro-AUC ≥ 0.88 才进方法阶段"),
    ("回退单任务，W3 预算全给集成与 Mondrian", "回退单任务，决策层预算全给集成与 Mondrian"),
    ("第 1 周训练慢", "训练慢"), ("第 2 周多任务无增益", "多任务无增益"),
    ("第 3 周解释/鲁棒性吃时间", "解释/鲁棒性吃时间"),
    ("连续两周门未过", "连续两次门未过"),
    ("L0 优先交付；周检查点按门验收；砍 L2 项但不砍 P0–P4", "最小集优先交付；检查点按门验收；砍扩展项但不砍 P0–P4"),
    ("表 15-1 的 L0 行达标", "表 15-1 的最小集行达标"),
    ("表 15-1 的 L0 行全部达标", "表 15-1 的最小集行全部达标"),
    ("仍不达标则降复杂度，回 L0 单骨干", "仍不达标则降复杂度，回最小集单骨干"),
    ("L1 默认", "默认配置"), ("L2 研究项", "扩展项"),
    ("三周内做", "方案内"), ("三周 / L1", "最小 / 默认"),
    ("L0 基线", "最小集"), ("L1 进阶", "默认配置"), ("L2 研究级", "扩展项"),
    ("L0 + ", "最小集 + "), ("L1 + ", "默认配置 + "),
    ("第 1 周划分/缓存不顺", "划分/缓存不顺"),
    ("□  三周条目全部完成，扩展条目按后续的增量追加。", "□  主线条目全部完成，扩展条目按需追加。"),
]
for tb in d.tables:
    for row in tb.rows:
        for c in row.cells:
            t = c.text
            nt = t
            for a, b in cell_fix:
                nt = nt.replace(a, b)
            if nt != t:
                cell_set(c, nt)

# 表 33 最后一行：未做→扩展项（已做）
for tb in d.tables:
    if tb.rows[0].cells[1].text.strip() == "方案内":
        for row in tb.rows[1:]:
            if row.cells[0].text.strip() == "未做":
                cell_set(row.cells[0], "扩展项（已做）")
                cell_set(row.cells[2], "见 16.5")

# ---------- 8. 段落兜底替换 ----------
pat = [
    ("三周主线", "本项目方案"), ("三周方案", "本项目方案"), ("三周版", "最小集版"),
    ("六周计划", "追加实验"), ("六周方案", "本项目方案"), ("四周主线", "本项目方案"),
    ("四周方案", "本项目方案"), ("L1-light", "默认配置"), ("L1", "默认配置"),
    ("L2", "扩展项"), ("L0", "最小集"),
    ("第 4 周及以后", "后续扩展"), ("第 4 周起", "后续"), ("W5–W6", "追加实验"),
    ("W1–W3", "实施阶段"), ("W1–W4", "主线阶段"),
]
for p in d.paragraphs:
    t = p.text
    if any(a in t for a in ("三周", "六周", "四周", "L0", "L1", "L2", "W1", "W5", "每周")):
        nt = t
        for a, b in pat:
            nt = nt.replace(a, b)
        nt = (nt.replace("本项目方案方案", "本项目方案")
                .replace("每周检查点", "每个检查点")
                .replace("前面三周的调参", "前面的调参")
                .replace("即「一周可运行、两周较稳、三周完整」的来源", "所需工时")
                .replace("□  三周条目全部完成，扩展条目按后续的增量追加。", "□  主线条目全部完成，扩展条目按需追加。"))
        if nt != t:
            set_text(p, nt)

# ---------- 9. 版本信息 ----------
d.tables[0].rows[0].cells[1].text = "v3.7（单一方案；仅使用给定数据集；含执行结果与追加实验回写）"

d.save(OUT)
print("saved", OUT)
