"""Insert the generated result figures into plan v3.8 and report v1.4.

Idempotent guard: refuses to run if the docs already contain inline figures.
Overwrites the two docx files in place; a one-time backup is kept under
.tmp/pre_figs/.
"""
import os
import shutil
from copy import deepcopy

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph

from cxr_config import WS
EXP = os.path.join(WS, "cxr-tri", "experiments")
PLAN = os.path.join(WS, "胸部X线三分类项目_进阶技术方案_v3.8.docx")
REP = os.path.join(WS, "胸部X线三分类项目_结题报告_v1.4.docx")
BAK = os.path.join(WS, ".tmp", "pre_figs")

FIGS = {
    "roc": "fig_roc.png",
    "confusion": "fig_confusion.png",
    "cam": "fig_cam.png",
    "ablation": "fig_ablation.png",
    "corruption": "fig_corruption_p8.png",
}


def strip_bookmarks(p_el):
    for tag in ("w:bookmarkStart", "w:bookmarkEnd"):
        for el in p_el.findall(".//" + qn(tag)):
            el.getparent().remove(el)


def set_text(p, text):
    runs = p.runs
    if not runs:
        p.add_run(text)
        return
    runs[0].text = text
    for r in runs[1:]:
        r._r.getparent().remove(r._r)


def find_para(doc, needle):
    hits = [p for p in doc.paragraphs if p.text.strip().startswith(needle)]
    if len(hits) != 1:
        raise RuntimeError("anchor %r matched %d paragraphs" % (needle, len(hits)))
    return hits[0]


def insert_text_before(target, template, text):
    el = deepcopy(template._p)
    strip_bookmarks(el)
    target._p.addprevious(el)
    p = Paragraph(el, target._parent)
    set_text(p, text)
    return p


def insert_image_before(target, template, path, width_cm):
    el = deepcopy(template._p)
    strip_bookmarks(el)
    for child in list(el):
        if child.tag != qn("w:pPr"):
            el.remove(child)
    target._p.addprevious(el)
    p = Paragraph(el, target._parent)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = None
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.keep_with_next = True
    run = p.add_run()
    run.add_picture(path, width=Cm(width_cm))
    return p


def insert_caption_before(target, template, text):
    p = insert_text_before(target, template, text)
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(9)
    return p


def backup(path, name):
    os.makedirs(BAK, exist_ok=True)
    dst = os.path.join(BAK, name)
    if not os.path.exists(dst):
        shutil.copy2(path, dst)


def patch_report():
    backup(REP, "report_v1.4_pre_figs.docx")
    doc = Document(REP)
    if len(doc.inline_shapes) != 0:
        raise RuntimeError("report already has %d inline images; refusing" % len(doc.inline_shapes))

    body = find_para(doc, "限度：test 上 Normal 类覆盖率")
    cap = find_para(doc, "表 15  多任务消融")
    body_plain = find_para(doc, "相对单任务基线（合并 OOF macro-AUC 0.9845），三臂的配对差值")

    # --- section 5: test ROC + confusion matrix ---
    target = find_para(doc, "6  机制实验：遮挡训练")
    insert_text_before(
        target, body,
        "图 1 与图 2 给出 test 集（n=520）的图形化结果：macro-AUC 0.9851，accuracy 0.9154，"
        "macro-F1 0.9173。ROC 为三类 OvR 曲线，各类 AUC 为 Normal 0.9773、Lung_Opacity 0.9784、"
        "Viral 0.9997；混淆矩阵中的错误集中在 Normal 与 Lung_Opacity 互混（19 张与 20 张），"
        "Viral 召回 161/165=0.9758。",
    )
    insert_image_before(target, body_plain, os.path.join(EXP, FIGS["roc"]), 12.6)
    insert_caption_before(
        target, cap,
        "图 1  test 集三类 OvR ROC 曲线（n=520；各类 AUC 与 macro-AUC 0.9851）",
    )
    insert_image_before(target, body_plain, os.path.join(EXP, FIGS["confusion"]), 11.5)
    insert_caption_before(
        target, cap,
        "图 2  test 集混淆矩阵（行=真实类，列=预测类；n=520，accuracy 0.9154）",
    )

    # --- section 6.1: Grad-CAM gallery ---
    target = find_para(doc, "6.2  集成评估（P9）")
    insert_text_before(
        target, body_plain,
        "图 3 为该基线下 6 张 dev 样例的 Grad-CAM（每类 2 张，取掩膜可用行按路径排序的前 2 张；"
        "模型为未见过该样本的折外模型）。热图大范围弥散并频繁落在肺野之外，与表 7 的定量结论一致。",
    )
    insert_image_before(target, body_plain, os.path.join(EXP, FIGS["cam"]), 15.8)
    insert_caption_before(
        target, cap,
        "图 3  dev 集 Grad-CAM 样例（160 / norm5，折外模型；每类 2 张）",
    )

    # --- section 6.4: P7/P8 ablation forest + corruption heatmap ---
    target = find_para(doc, "综上，P7 与 P8 均未给出超过单任务基线")
    insert_text_before(
        target, body_plain,
        "图 4 汇总了 P7/P8 六臂相对基线的 Δ macro-AUC 与 95% CI；图 5 给出 P8 各臂在 clean 与 "
        "8 种 corruption 下的 OOF accuracy 及平均 MRER（与表 15–17 同源）。",
    )
    insert_image_before(target, body_plain, os.path.join(EXP, FIGS["ablation"]), 15.8)
    insert_caption_before(
        target, cap,
        "图 4  P7/P8 各臂相对基线的 Δ macro-AUC（95% 簇 bootstrap CI，dev OOF）",
    )
    insert_image_before(target, body_plain, os.path.join(EXP, FIGS["corruption"]), 15.8)
    insert_caption_before(
        target, cap,
        "图 5  P8 各臂在 clean 与 8 种 corruption 下的 OOF accuracy 及平均 MRER（dev OOF）",
    )

    doc.save(REP)
    return len(doc.inline_shapes)


def patch_plan():
    backup(PLAN, "plan_v3.8_pre_figs.docx")
    doc = Document(PLAN)
    if len(doc.inline_shapes) != 0:
        raise RuntimeError("plan already has %d inline images; refusing" % len(doc.inline_shapes))

    heading_tpl = find_para(doc, "16.6  消融补充实验（P7/P8）")
    body_tpl = find_para(doc, "综上，P7 与 P8 均未给出超过单任务基线")
    cap_tpl = find_para(doc, "表 16-2  多任务消融")
    intro_anchor = find_para(doc, "本章回写本项目方案的实际执行结果")
    set_text(intro_anchor, intro_anchor.text.rstrip() + "关键结果图见 16.7。")

    target = find_para(doc, "附录 A  参考资料")
    insert_text_before(target, heading_tpl, "16.7  关键结果图")
    insert_text_before(
        target, body_tpl,
        "本节汇总关键结果图：图 16-1、图 16-2 为 test 一次性评估（与结题报告 §5 一致），"
        "图 16-3 为 Grad-CAM 样例（报告 §6.1），图 16-4、图 16-5 为 P7/P8 消融（16.6）。"
        "图仅作展示，具体数字以本章表格与 16.3 为准。",
    )
    plan_figs = [
        ("roc", 12.6, "图 16-1  test 集三类 OvR ROC 曲线（n=520；macro-AUC 0.9851）"),
        ("confusion", 11.5, "图 16-2  test 集混淆矩阵（n=520；accuracy 0.9154）"),
        ("cam", 15.8, "图 16-3  dev 集 Grad-CAM 样例（160 / norm5，折外模型；每类 2 张）"),
        ("ablation", 15.8, "图 16-4  P7/P8 各臂相对基线的 Δ macro-AUC（95% CI）"),
        ("corruption", 15.8, "图 16-5  P8 各臂的 clean 与 corruption accuracy 及平均 MRER（dev OOF）"),
    ]
    for key, width, caption in plan_figs:
        insert_image_before(target, body_tpl, os.path.join(EXP, FIGS[key]), width)
        insert_caption_before(target, cap_tpl, caption)

    doc.save(PLAN)
    return len(doc.inline_shapes)


if __name__ == "__main__":
    nr = patch_report()
    np_ = patch_plan()
    print("report inline images:", nr)
    print("plan inline images:", np_)
