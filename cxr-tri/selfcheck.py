# -*- coding: utf-8 -*-
"""项目自检 v1.1：交付物、样本与划分、泄漏、数字一致性、文档一致性与版式。

用法：用可读取 python-docx 的 Python 运行本脚本；结果写入 cxr-tri/selfcheck.json。
不重训模型，不修改任何文档，只读比对。
"""
from __future__ import annotations

import csv
import json
import os
import re
import zipfile
from collections import Counter
from datetime import datetime
from statistics import mean

from cxr_config import WS
TRI = os.path.join(WS, "cxr-tri")
M = os.path.join(TRI, "manifests", "frozen_v2")
E = os.path.join(TRI, "experiments")

CATS = ["交付物完整性", "样本与划分", "泄漏检查", "数字一致性", "文档一致性", "版式与图表"]
checks = []


def check(cat, name, cond, detail=""):
    checks.append({"category": cat, "name": name, "ok": bool(cond), "detail": detail})


def load(name):
    with open(os.path.join(M, name), encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def close(x, y, tol=5e-4):
    return abs(float(x) - float(y)) <= tol


def doc_text(p):
    with zipfile.ZipFile(p) as z:
        xml = z.read("word/document.xml").decode("utf-8")
    return re.sub(r"<[^>]+>", "", xml)


# ---------------- A. files ----------------
DOCS = [
    "胸部X线三分类项目_进阶技术方案_v3.8.docx",
    "胸部X线三分类项目_结题报告_v1.4.docx",
    "胸部X线三分类_项目总结_提交版_v1.4.docx",
    "P6正式基线_结果与四项修正_v1.0.docx",
    "校准、保形与遮挡机制实验_执行记录_v1.0.docx",
    "机制补充分析_Grad-CAM与删除曲线_v1.1.docx",
    "输入消融与CAM对照表_v1.0.docx",
    "P9集成正式评估_v1.0.docx",
    "胸部X线三分类_来源异质性专项报告_v1.1.docx",
    "审计整改记录_来源匹配与同样本对照_v1.0.docx",
    "Grad-CAM分辨率与特征层对照_320+denseblock3_v1.0.docx",
    "追加实验记录_v1.0.docx",
    "四周方案第5-6周执行记录_v1.0.docx",
]

ARTIFACTS = [
    "p6_formal/summary.json", "calib_conformal/test_eval.json",
    "calib_conformal/report_S1S2.json", "calib_conformal/artifacts.json",
    "mechanism/summary.json", "robustness/conv20.json",
    "p9_ensemble/summary.json", "occl/summary.json",
    "frozen_v2_results_norm/same_sample_summary.json",
    "r320/probe_base160.json", "r320/probe.json",
    "p7/summary.json", "p8/summary.json", "p8/corruption.json",
    "ssl/ssl_probe.json", "edl/report_e2e.json", "edl/report.json",
    "distill/report.json", "source_strat.json",
]

for d in DOCS:
    p = os.path.join(WS, d)
    check("交付物完整性", f"文档存在 {d}", os.path.exists(p),
          f"{os.path.getsize(p)}B" if os.path.exists(p) else "missing")
    pdf = p[:-5] + ".pdf"
    check("交付物完整性", f"PDF 存在 {os.path.basename(pdf)}",
          os.path.exists(pdf) and os.path.getsize(pdf) > 1000,
          f"{os.path.getsize(pdf)}B" if os.path.exists(pdf) else "missing")

for rel in ARTIFACTS:
    p = os.path.join(E, rel)
    check("交付物完整性", f"实验产物 {rel}", os.path.exists(p),
          f"{os.path.getsize(p)}B" if os.path.exists(p) else "missing")

# ---------------- B. cohort ----------------
dev, cal, test = load("dev_folds_v2.csv"), load("calib_v2.csv"), load("test_v2.csv")
man = load("manifest_v2.csv")
iso = [r for r in man if r.get("split") == "excluded"]
check("样本与划分", "清单 3,475（含 2 张隔离）", len(man) == 3475, str(len(man)))
check("样本与划分", "隔离 2 张", len(iso) == 2, str(len(iso)))
check("样本与划分", "保留 3,473", len(man) - len(iso) == 3473, str(len(man) - len(iso)))
check("样本与划分", "dev 2,431", len(dev) == 2431, str(len(dev)))
check("样本与划分", "calib 522", len(cal) == 522, str(len(cal)))
check("样本与划分", "test 520", len(test) == 520, str(len(test)))
check("样本与划分", "三段之和", len(dev) + len(cal) + len(test) == 3473)

kept = Counter(r["class"] for r in dev + cal + test)
for c, n in [("Normal", 1249), ("Lung_Opacity", 1124), ("Viral Pneumonia", 1100)]:
    check("样本与划分", f"保留类别计数 {c}", kept[c] == n, f"{kept[c]} vs {n}")
mask_rows = [r for r in dev if r.get("mask_available") == "1"]
check("样本与划分", "dev 掩膜行 1,898", len(mask_rows) == 1898, str(len(mask_rows)))

# ---------------- C. leaks ----------------
for k in ("md5", "orig"):
    a = {r.get(k, "") for r in dev if r.get(k)}
    b = {r.get(k, "") for r in cal if r.get(k)}
    c = {r.get(k, "") for r in test if r.get(k)}
    inter = a & b | a & c | b & c
    check("泄漏检查", f"跨集合 {k} 交集", len(inter) == 0, str(list(inter)[:3]))
uniq = set(r["path"] for r in man)
check("泄漏检查", "路径唯一", len(uniq) == len(man))

# ---------------- D. numbers vs artifacts ----------------
s6 = jload(os.path.join(E, "p6_formal/summary.json"))
per_rep = s6.get("per_rep") or []
pooled = [r["pooled_oof_macro_auc"] for r in per_rep]
check("数字一致性", "P6 三重复合并 OOF 均值 0.9845", close(mean(pooled), 0.984527, 2e-4),
      f"{mean(pooled):.6f}")
check("数字一致性", "P6 折均值 0.9846 ± 0.0046",
      close(s6["rep_mean"]["fold_macro_auc_mean"], 0.9846, 1e-4)
      and close(s6["rep_mean"]["fold_macro_auc_std"], 0.0046, 1e-4),
      f"{s6['rep_mean']['fold_macro_auc_mean']:.4f} ± {s6['rep_mean']['fold_macro_auc_std']:.4f}")

te = jload(os.path.join(E, "calib_conformal/test_eval.json"))
check("数字一致性", "test macro-AUC 0.985119", close(te["macro_auc"], 0.985119, 1e-5),
      str(te["macro_auc"]))
check("数字一致性", "test AUC CI [0.9771, 0.9919]",
      close(te["macro_auc_ci95_cluster"][0], 0.9771, 2e-4)
      and close(te["macro_auc_ci95_cluster"][1], 0.9919, 2e-4),
      str(te["macro_auc_ci95_cluster"]))
check("数字一致性", "test accuracy 0.9154 / macro-F1 0.9173",
      close(te["accuracy"], 0.9154, 2e-4) and close(te["macro_f1"], 0.9173, 2e-4),
      f"{te['accuracy']} / {te['macro_f1']}")
check("数字一致性", "test Viral 召回 0.9758", close(te["per_class_recall"]["Viral"], 0.9758, 2e-4),
      str(te["per_class_recall"]["Viral"]))
conf = te["confusion"]
check("数字一致性", "test 混淆矩阵与 39 张互混",
      conf == [[167, 19, 1], [20, 148, 0], [4, 0, 161]] and conf[0][1] + conf[1][0] == 39,
      str(conf))
check("数字一致性", "test ECE 0.0368", close(te["ece"], 0.0368, 1e-4), str(te["ece"]))
cf = te["conformal"]
check("数字一致性", "保形覆盖 0.9058", close(cf["coverage"], 0.9058, 2e-4), str(cf["coverage"]))
check("数字一致性", "保形平均集合 1.2231", close(cf["mean_set_size"], 1.2231, 2e-4),
      str(cf["mean_set_size"]))
check("数字一致性", "保形空集 0.0692", close(cf["frac_empty"], 0.0692, 5e-4), str(cf["frac_empty"]))
check("数字一致性", "test Normal 覆盖 0.861", close(cf["per_class_coverage"]["Normal"], 0.861, 5e-4),
      str(cf["per_class_coverage"]["Normal"]))

art = jload(os.path.join(E, "calib_conformal/artifacts.json"))
check("数字一致性", "温度 0.853888", close(art["temperature"], 0.853888, 1e-5),
      str(art["temperature"]))
s12 = jload(os.path.join(E, "calib_conformal/report_S1S2.json"))
check("数字一致性", "calib-B 样本外 ECE 0.0230",
      close(s12["S1_ece"]["B_out_of_sample_after"], 0.0230, 2e-4),
      str(s12["S1_ece"]["B_out_of_sample_after"]))
check("数字一致性", "calib-A 临时覆盖 0.9346 / 集合 1.2731",
      close(s12["S2_coverage_on_A_heldout"]["coverage"], 0.9346, 2e-4)
      and close(s12["S2_coverage_on_A_heldout"]["mean_set_size"], 1.2731, 2e-4),
      str(s12["S2_coverage_on_A_heldout"]["coverage"]))

base = jload(os.path.join(E, "r320/probe_base160.json"))
check("数字一致性", "CAM 批量 n=1,898 / 肺内 0.298107 / 指向 0.270285",
      base["n"] == 1898 and close(base["cam_energy_inside_lung_mean"], 0.298107, 5e-4)
      and close(base["pointing_game_accuracy"], 0.270285, 5e-4),
      f"n={base['n']}, inside={base['cam_energy_inside_lung_mean']:.6f}")
check("数字一致性", "CAM 删除 0.682013 vs 随机 0.702306",
      close(base["deletion_auc_cam_mean"], 0.682013, 5e-4)
      and close(base["deletion_auc_random_mean"], 0.702306, 5e-4),
      f"{base['deletion_auc_cam_mean']:.6f} / {base['deletion_auc_random_mean']:.6f}")

arms = jload(os.path.join(E, "frozen_v2_results_norm/same_sample_summary.json"))
for arm, val in [("full", 0.9845), ("lung", 0.9808), ("border", 0.9493), ("maskonly", 0.9523)]:
    check("数字一致性", f"四臂 {arm} {val}", close(arms[arm]["macro_auc_mean"], val, 1e-4),
          str(arms[arm]["macro_auc_mean"]))
check("数字一致性", "四臂 n=1,898", all(arms[a]["n"] == 1898 for a in ["full", "lung", "border", "maskonly"]))
occ = arms["occlusion"]
check("数字一致性", "推理期去边缘 0.8396 / 仅肺野 0.5653",
      close(occ["edge_zeroed"]["macro_auc"], 0.8396, 1e-4)
      and close(occ["lung_limited"]["macro_auc"], 0.5653, 1e-4),
      f"{occ['edge_zeroed']['macro_auc']} / {occ['lung_limited']['macro_auc']}")
oc = jload(os.path.join(E, "occl/summary.json"))
check("数字一致性", "S4 control original 0.9829 / outside_only 0.8302",
      close(oc["control"]["eval_variants"]["original"]["macro_auc"], 0.9829, 1e-4)
      and close(oc["control"]["eval_variants"]["outside_only"]["macro_auc"], 0.8302, 1e-4),
      str(oc["control"]["eval_variants"]))
check("数字一致性", "S4 occl original 0.9842 / outside_only 0.9161",
      close(oc["occl"]["eval_variants"]["original"]["macro_auc"], 0.9842, 1e-4)
      and close(oc["occl"]["eval_variants"]["outside_only"]["macro_auc"], 0.9161, 1e-4),
      str(oc["occl"]["eval_variants"]))

c20 = jload(os.path.join(E, "robustness/conv20.json"))
check("数字一致性", "20 轮 OOF 0.9854 / 折均值 0.9857 ± 0.0028",
      close(c20["oof_macro_auc"], 0.9854, 1e-4) and close(c20["fold_mean"], 0.9857, 1e-4)
      and close(c20["fold_std"], 0.0028, 1e-4),
      f"{c20['oof_macro_auc']} / {c20['fold_mean']} ± {c20['fold_std']}")

p9 = jload(os.path.join(E, "p9_ensemble/summary.json"))
check("数字一致性", "集成 0.987614", close(p9["ensemble"]["macro_auc"], 0.987614, 1e-5),
      str(p9["ensemble"]["macro_auc"]))
check("数字一致性", "集成 CI 下界 0.9840", close(p9["ensemble"]["macro_auc_ci95"][0], 0.9840, 2e-4),
      str(p9["ensemble"]["macro_auc_ci95"]))
check("数字一致性", "集成配对 Δ +0.0031（CI −0.0023~+0.0086）",
      close(p9["paired_delta_vs_rep0"]["delta"], 0.0031, 1e-4)
      and close(p9["paired_delta_vs_rep0"]["ci95"][0], -0.0023, 2e-4)
      and close(p9["paired_delta_vs_rep0"]["ci95"][1], 0.0086, 2e-4),
      str(p9["paired_delta_vs_rep0"]))

p7 = jload(os.path.join(E, "p7/summary.json"))
expect7 = {"single": 0.984529, "abn": 0.98493, "roi": 0.982472, "full": 0.982863}
check("数字一致性", "P7 四臂 OOF（single/abn/roi/full）",
      all(close(p7["arms"][a]["pooled_macro_auc"], v, 1e-5) for a, v in expect7.items()),
      "; ".join(f"{a}={p7['arms'][a]['pooled_macro_auc']}" for a in expect7))
p7ci = all(p7["arms"][a]["vs_single"]["ci95"][0] < 0 < p7["arms"][a]["vs_single"]["ci95"][1]
           for a in ["abn", "roi", "full"])
check("数字一致性", "P7 三臂 ΔAUC 95% CI 均跨 0", p7ci,
      "; ".join(str(p7["arms"][a]["vs_single"]["ci95"]) for a in ["abn", "roi", "full"]))
check("数字一致性", "P7 dev n=2431 / rep0 / 5 折 / 10 轮 / 掩膜 1,898",
      p7["config"]["n"] == 2431 and p7["config"]["rep"] == 0 and p7["config"]["folds"] == 5
      and p7["config"]["epochs"] == 10 and p7["config"]["mask_rows"] == 1898)

p8 = jload(os.path.join(E, "p8/summary.json"))
expect8 = {"none": 0.984529, "randaug": 0.986522, "fact": 0.983974, "mixstyle": 0.983843}
check("数字一致性", "P8 四臂 OOF（none/randaug/fact/mixstyle）",
      all(close(p8["arms"][a]["pooled_macro_auc"], v, 1e-5) for a, v in expect8.items()),
      "; ".join(f"{a}={p8['arms'][a]['pooled_macro_auc']}" for a in expect8))
p8ci = all(p8["arms"][a]["vs_none"]["ci95"][0] < 0 < p8["arms"][a]["vs_none"]["ci95"][1]
           for a in ["randaug", "fact", "mixstyle"])
check("数字一致性", "P8 三臂 ΔAUC 95% CI 均跨 0", p8ci,
      "; ".join(str(p8["arms"][a]["vs_none"]["ci95"]) for a in ["randaug", "fact", "mixstyle"]))

cor = jload(os.path.join(E, "p8/corruption.json"))
exp_cor = {
    "none": (0.9362, 2.3591), "randaug": (0.9424, 1.6888),
    "fact": (0.9358, 2.4048), "mixstyle": (0.9362, 2.1779),
}
for arm, (acc, mrer) in exp_cor.items():
    sm = cor[arm]["summary"]
    check("数字一致性", f"P8 corruption {arm} clean {acc} / MRER {mrer}",
          close(sm["clean_accuracy"], acc, 1e-4) and close(sm["mean_mrer"], mrer, 1e-4),
          f"{sm['clean_accuracy']} / {sm['mean_mrer']}")
worst_exp = {"none": 0.3719, "randaug": 0.5956, "fact": 0.3891, "mixstyle": 0.3427}
for arm, worst in worst_exp.items():
    entries = {k: v for k, v in cor[arm].items() if isinstance(v, dict) and "accuracy" in v}
    kmin = min(entries, key=lambda k: entries[k]["accuracy"])
    check("数字一致性", f"P8 corruption {arm} 最差 {worst}（gauss_0.10）",
          kmin == "gauss_0.10" and close(entries[kmin]["accuracy"], worst, 1e-4),
          f"{kmin}={entries[kmin]['accuracy']}")

# 旧 15 模型矩阵：留档并标注作废，新文档不得引用其数字
old = jload(os.path.join(E, "robustness/corruption.json"))
check("数字一致性", "旧稳健性矩阵留档（clean 0.9868/0.9994，已作废）",
      close(old["clean"]["accuracy"], 0.9868, 1e-4) and close(old["clean"]["macro_auc"], 0.9994, 1e-4)
      and os.path.exists(os.path.join(E, "robustness", "SUPERSEDED.md")),
      "robustness/corruption.json + SUPERSEDED.md")

ssl = jload(os.path.join(E, "ssl/ssl_probe.json"))
sslmap = {r["name"]: r for r in ssl["results"]}
check("数字一致性", "自监督/随机/有监督 AUC 0.9647 / 0.9294 / 0.9656",
      close(sslmap["ssl_simclr"]["macro_auc"], 0.9647, 2e-4)
      and close(sslmap["random_init"]["macro_auc"], 0.9294, 2e-4)
      and close(sslmap["supervised_scratch"]["macro_auc"], 0.9656, 2e-4),
      "; ".join(f"{k}={v['macro_auc']:.4f}" for k, v in sslmap.items()))

edl = jload(os.path.join(E, "edl/report_e2e.json"))
check("数字一致性", "EDL 端到端 AUC 0.9889 / acc 0.9399 / ECE 0.1222",
      close(edl["edl"]["macro_auc"], 0.9889, 2e-4) and close(edl["edl"]["acc"], 0.9399, 2e-4)
      and close(edl["edl"]["ece"], 0.1222, 2e-4),
      f"{edl['edl']['macro_auc']:.4f} / {edl['edl']['acc']:.4f} / {edl['edl']['ece']:.4f}")
check("数字一致性", "EDL softmax ECE 0.0167", close(edl["softmax_baseline"]["ece"], 0.0167, 2e-4),
      str(edl["softmax_baseline"]["ece"]))
edl_old = jload(os.path.join(E, "edl/report.json"))
check("数字一致性", "EDL 冻结教师探针 acc 0.8466 / ECE 0.2515",
      close(edl_old["edl"]["acc"], 0.8466, 2e-4) and close(edl_old["edl"]["ece"], 0.2515, 2e-4),
      f"{edl_old['edl']['acc']:.4f} / {edl_old['edl']['ece']:.4f}")

dist = jload(os.path.join(E, "distill/report.json"))
check("数字一致性", "蒸馏 0.9475 / 教师 0.9876 / ONNX 6,093,344B / 3.08ms",
      close(dist["macro_auc"], 0.9475, 2e-4) and close(dist["teacher_macro_auc"], 0.9876, 2e-4)
      and dist["onnx_bytes"] == 6093344 and close(dist["cpu_latency_ms_ort"], 3.08, 0.01),
      f"{dist['macro_auc']:.4f} / {dist['teacher_macro_auc']:.4f} / {dist['onnx_bytes']}")

src = jload(os.path.join(E, "source_strat.json"))
bs = src["by_source"]
check("数字一致性", "来源 ECE rsna 0.0087 / kaggle 0.0405 / unknown 0.0248",
      close(bs["rsna"]["ece"], 0.0087, 2e-4)
      and close(bs["kaggle_cxr"]["ece"], 0.0405, 2e-4)
      and close(bs["unknown"]["ece"], 0.0248, 2e-4),
      f"{bs['rsna']['ece']:.4f} / {bs['kaggle_cxr']['ece']:.4f} / {bs['unknown']['ece']:.4f}")
check("数字一致性", "rsna Normal/Opacity AUC 0.9603",
      close(bs["rsna"]["normal_vs_opacity"]["auc_p_normal"], 0.9603, 2e-4),
      str(bs["rsna"]["normal_vs_opacity"]["auc_p_normal"]))

# ---------------- E. doc text ----------------
texts = {}
for d in DOCS:
    p = os.path.join(WS, d)
    if os.path.exists(p):
        texts[d] = doc_text(p)
report_name = "胸部X线三分类项目_结题报告_v1.4.docx"
plan_name = "胸部X线三分类项目_进阶技术方案_v3.8.docx"
sub_name = "胸部X线三分类_项目总结_提交版_v1.4.docx"
report_t, plan_t, sub_t = texts.get(report_name, ""), texts.get(plan_name, ""), texts.get(sub_name, "")

stale_rules = {
    report_name: ["0.0249", "各约 1.5%", "12.64", "12.6411", "0.9868", "0.9994", "0.6187", "0.3821"],
    plan_name: ["0.0249", "12.64", "12.6411", "0.9868", "0.9994", "0.6187", "0.3821", "0.4602", "0.4554"],
    sub_name: ["0.0249", "12.64", "12.6411", "0.9868", "0.9994", "0.6187", "0.3821", "0.4602", "0.4554"],
}
for dname, bad in stale_rules.items():
    t = texts.get(dname, "")
    hits = [b for b in bad if b in t]
    check("文档一致性", f"旧数字清理 {dname}", not hits, str(hits))

required = {
    report_name: ["0.0368", "共 39 张，占 7.5%", "2.36", "0.3719", "0.9362", "0.6820",
                  "0.9876", "0.1222", "0.9475", "0.0087", "0.0405", "0.0248"],
    plan_name: ["v3.8", "2.3591", "0.3719", "0.9362", "0.9849", "0.9865", "作废", "16.7"],
    sub_name: ["v1.4", "0.0368", "2.36", "0.3719", "0.9362", "0.9849", "0.9865", "P7", "P8"],
}
for dname, need in required.items():
    t = texts.get(dname, "")
    missing = [x for x in need if x not in t]
    check("文档一致性", f"关键新数字/口径在工作版本中 {dname}", not missing, str(missing))

check("文档一致性", "报告保留 CAM 旧口径更正说明",
      all(x in report_t for x in ["0.4602", "0.6820", "0.7023"]))
check("文档一致性", "方案含作废说明与 v3.8 页脚", "作废" in plan_t and "v3.8" in plan_t)
check("文档一致性", "Chowdhury DOI 在老版方案之外仍保留",
      "10.1109/ACCESS.2020.3040197" in plan_t)
mech_doc = texts.get("机制补充分析_Grad-CAM与删除曲线_v1.1.docx", "")
check("文档一致性", "机制 v1.1 含 0.298 与更正说明",
      "0.298" in mech_doc and ("更正" in mech_doc or "勘误" in mech_doc))

# ---------------- F. layout & figures ----------------
import docx as dx

wide = []
total_tables = 0
for d in DOCS:
    p = os.path.join(WS, d)
    if not os.path.exists(p):
        continue
    dd = dx.Document(p)
    total_tables += len(dd.tables)
    for i, t in enumerate(dd.tables):
        w = sum(c.width.cm for c in t.rows[0].cells if c.width)
        if w > 16.3:
            wide.append(f"{d} 表{i+1} {w:.1f}cm")
check("版式与图表", f"表格宽度 ≤16.3cm（共 {total_tables} 张表）", not wide, "; ".join(wide[:3]))
check("版式与图表", "报告 v1.4 嵌入 5 张图", len(dx.Document(os.path.join(WS, report_name)).inline_shapes) == 5,
      str(len(dx.Document(os.path.join(WS, report_name)).inline_shapes)))
check("版式与图表", "方案 v3.8 嵌入 5 张图", len(dx.Document(os.path.join(WS, plan_name)).inline_shapes) == 5,
      str(len(dx.Document(os.path.join(WS, plan_name)).inline_shapes)))
figs = ["fig_roc.png", "fig_confusion.png", "fig_cam.png", "fig_ablation.png", "fig_corruption_p8.png"]
for f in figs:
    p = os.path.join(E, f)
    check("版式与图表", f"图文件存在 {f}", os.path.exists(p) and os.path.getsize(p) > 20000,
          f"{os.path.getsize(p)}B" if os.path.exists(p) else "missing")

# ---------------- report ----------------
ok_items = [c for c in checks if c["ok"]]
bad_items = [c for c in checks if not c["ok"]]
by_cat = []
for c in CATS:
    sub = [x for x in checks if x["category"] == c]
    by_cat.append({"name": c, "total": len(sub), "ok": sum(1 for x in sub if x["ok"]),
                   "issues": sum(1 for x in sub if not x["ok"])})
result = {
    "version": "1.1",
    "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    "summary": {"total": len(checks), "ok": len(ok_items), "issues": len(bad_items),
                "documents": len(DOCS), "artifacts": len(ARTIFACTS),
                "categories": by_cat},
    "checks": checks,
}
with open(os.path.join(TRI, "selfcheck.json"), "w", encoding="utf-8") as f:
    json.dump(result, f, ensure_ascii=False, indent=1)

print("== OK:", len(ok_items), "ISSUES:", len(bad_items), "TOTAL:", len(checks))
for c in bad_items:
    print("  [!!]", c["category"], "|", c["name"], "|", c["detail"])
for c in by_cat:
    print("  ", c["name"], f"{c['ok']}/{c['total']}")
