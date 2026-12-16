"""修正 v1.4 报告与 v3.8 方案中已发现的数字不一致（2026-12-15）.

1. 旧 robustness/corruption.json 的 15 模型矩阵按 rep0 折号取用三个重复的模型，
   样本在 rep1/rep2 上并非留出，clean 指标虚高，已作废；改用 P8 统一脚本的
   none 臂（dev 5 折 rep0 OOF）重算的矩阵。
2. 报告结论段：test ECE 0.0249 → 0.0368；Normal/Lung_Opacity 互混 “各约 1.5%”
   → 共 39 张、占 7.5%。
3. 方案 16.3 补写旧矩阵作废说明；16.1 汇总表同步新数字。

运行前会备份到 .tmp/pre_consistency/；不重跑旧脚本，不覆盖已插入的图。
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from docx import Document

WS = Path(r"C:\Users\12396\Documents\deepseek-harness\default-workspace")
REPORT = WS / "胸部X线三分类项目_结题报告_v1.4.docx"
PLAN = WS / "胸部X线三分类项目_进阶技术方案_v3.8.docx"
P8_CORR = WS / "cxr-tri" / "experiments" / "p8" / "corruption.json"
BACKUP_DIR = WS / ".tmp" / "pre_consistency"

ORDER = [
    "clean", "gauss_0.02", "gauss_0.05", "gauss_0.10",
    "blur_1", "blur_2", "contrast_0.6", "contrast_1.5", "jpeg_30",
]


def set_text(paragraph, text: str) -> None:
    """保留段落样式与首 run 的字符格式，整段换成 text。"""
    runs = paragraph.runs
    if not runs:
        paragraph.add_run(text)
        return
    runs[0].text = text
    for r in runs[1:]:
        r._element.getparent().remove(r._element)


def set_cell(cell, text: str) -> None:
    p = cell.paragraphs[0]
    set_text(p, text)


def find_table(doc, first_header: str, contains: str):
    for t in doc.tables:
        hdr = [c.text.strip() for c in t.rows[0].cells]
        if hdr and hdr[0] == first_header and any(contains in h for h in hdr):
            return t
    raise KeyError(f"table not found: header {first_header!r} / {contains!r}")


def fill_robustness_table(table, mrer_digits: int, clean_mrer: str) -> None:
    rows = {r.cells[0].text.strip(): r for r in table.rows[1:]}
    for cond in ORDER:
        if cond not in rows:
            raise KeyError(f"missing row {cond}")
        v = DATA[cond]
        if cond == "clean":
            vals = (f"{v['accuracy']:.4f}", f"{v['macro_auc']:.4f}", clean_mrer)
        else:
            vals = (f"{v['accuracy']:.4f}", f"{v['macro_auc']:.4f}", f"{v['mrer']:.{mrer_digits}f}")
        for c, val in zip(rows[cond].cells[1:4], vals):
            set_cell(c, val)


def main() -> None:
    global DATA
    DATA = json.loads(P8_CORR.read_text(encoding="utf-8"))["none"]
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for p in (REPORT, PLAN):
        dst = BACKUP_DIR / p.name
        if not dst.exists():
            shutil.copy2(p, dst)

    # ---------------- 结题报告 v1.4 ----------------
    d = Document(REPORT)
    p22 = d.paragraphs[22]
    assert p22.text.startswith("20 轮收敛性"), p22.text[:40]
    set_text(
        p22,
        "20 轮收敛性：OOF macro-AUC 0.9854（10 轮 0.9845），折均值 0.9857 ± 0.0028——"
        "轮数不是瓶颈。9 种 corruption 在 dev OOF 上用 P8 同一脚本的无增强臂重算："
        "clean accuracy 0.9362，σ=0.05 时跌到 0.60（macro-AUC 0.886），σ=0.10 最差 0.3719"
        "（0.6810），平均 MRER 2.36；对对比度与轻度模糊稳健。",
    )
    t4 = find_table(d, "输入条件", "MRER")
    assert len(t4.rows) == 10
    fill_robustness_table(t4, mrer_digits=2, clean_mrer="0.00")

    p58 = d.paragraphs[58]
    assert p58.text.startswith("能做："), p58.text[:30]
    set_text(
        p58,
        "能做：同一来源内三分类的排序与概率估计基本可靠（macro-AUC 0.9851、校准后 ECE 0.0368），"
        "错误集中在 Normal 与 Lung_Opacity 互混（共 39 张，占 7.5%），Viral 召回 0.9758；"
        "协议、折划分与权重都已固定，可复现。",
    )
    d.save(REPORT)
    print("report saved:", len(d.tables), "tables,", len(d.inline_shapes), "images")

    # ---------------- 技术方案 v3.8 ----------------
    d = Document(PLAN)
    # 16.1 汇总表的 corruption 行
    t37 = find_table(d, "阶段", "产物")
    done_rob = False
    for row in t37.rows[1:]:
        if row.cells[0].text.strip() == "corruption 矩阵":
            set_cell(
                row.cells[2],
                "clean 0.9362 → 最差 0.3719；平均 MRER 2.3591（P8 同脚本重算）",
            )
            done_rob = True
    assert done_rob, "corruption row missing in 16.1 table"

    # 16.3 表前的说明段（原为空段）
    p338 = d.paragraphs[338]
    if not p338.text.strip():
        set_text(
            p338,
            "9 种 corruption 的基线结果取 P8 统一脚本的无增强臂（dev OOF，rep0 5 折），"
            "与 16.6 的 P8 矩阵同源。早期 15 模型矩阵按 rep0 折号取用三个重复的折模型，"
            "样本在 rep1/rep2 上并非留出，clean 指标虚高，已作废；旧产物仍留档，不再引用。",
        )
    else:
        raise AssertionError("paragraph 338 is not empty; refusing to overwrite")
    t38 = find_table(d, "输入条件", "MRER")
    assert len(t38.rows) == 10
    fill_robustness_table(t38, mrer_digits=4, clean_mrer="—")
    d.save(PLAN)
    print("plan saved:", len(d.tables), "tables,", len(d.inline_shapes), "images")


if __name__ == "__main__":
    main()
