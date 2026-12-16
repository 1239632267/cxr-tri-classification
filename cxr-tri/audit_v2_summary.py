# -*- coding: utf-8 -*-
"""Summarize frozen_v2 audit for the remediation note."""
import csv, json, os
from collections import Counter, defaultdict

M = r"C:\Users\12396\Documents\deepseek-harness\default-workspace\cxr-tri\manifests\frozen_v2"

rows = list(csv.DictReader(open(os.path.join(M, "manifest_v2.csv"), newline="", encoding="utf-8")))
dev = list(csv.DictReader(open(os.path.join(M, "dev_folds_v2.csv"), newline="", encoding="utf-8")))
audit = list(csv.DictReader(open(os.path.join(M, "link_audit_v2.csv"), newline="", encoding="utf-8")))

print("rows", len(rows), "dev", len(dev))
print("status", Counter(r["link_status"] for r in rows))
print("split x class:")
tab = defaultdict(Counter)
for r in rows:
    tab[r["split"]][r["class"]] += 1
for s, c in tab.items():
    print(" ", s, dict(c), sum(c.values()))
src = defaultdict(Counter)
for r in rows:
    if r["split"] != "excluded":
        src[(r["source"] or "unknown")][r["class"]] += 1
print("source x class:")
for s, c in src.items():
    print(" ", s or "unknown", dict(c))
amb = [a for a in audit if a["action"] == "ambiguous_kept_best"]
margins = [float(a["corr_margin"]) for a in amb if a["corr_margin"]]
print("ambiguous groups", len(amb), "margin min/med/max", min(margins), sorted(margins)[len(margins)//2], max(margins))
print("margin<0.01:", sum(1 for m in margins if m < 0.01), " <0.05:", sum(1 for m in margins if m < 0.05))
print("dup_bound groups", sum(1 for a in audit if a["action"] == "duplicate_images_bound"))