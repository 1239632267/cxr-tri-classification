# -*- coding: utf-8 -*-
"""Audit fixes to manifest_v2.csv / split_summary_v2.json before the formal baseline.

1. source column: currently the class directory (normal/lung_opacity/...). Re-fill the
   REAL provenance from source_manifest_final.csv (source_lib / source_url), keeping
   "unknown" for unlinked rows.
2. split_summary_v2.json: "excluded_reasons" wrongly lists 287 ambiguous-link rows that
   are KEPT as unknown-source. Split into genuinely excluded rows vs downgraded links.
3. Write a small source summary table for the formal report.
"""
import csv
import json
import os
from collections import Counter

from cxr_config import WS
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2")
FIN = os.path.join(WS, "cxr-tri", "manifests", "source_manifest_final.csv")

# real provenance per local image, from the oracle link table
prov = {}
with open(FIN, newline="", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        if r.get("link_status") == "linked":
            lib = (r.get("source_lib") or "unknown").strip().lower()
            url = (r.get("source_url") or "").strip()
            if lib in ("rsna", "kaggle_cxr"):
                prov[r["path"]] = lib
            elif "sirm" in url:
                prov[r["path"]] = "sirm"
            elif url:
                prov[r["path"]] = "linked-other"
        else:
            prov.setdefault(r["path"], "unknown")

src = os.path.join(MAN, "manifest_v2.csv")
rows = list(csv.DictReader(open(src, newline="", encoding="utf-8")))
cols = list(rows[0].keys())
for r in rows:
    r["source"] = prov.get(r["path"], "unknown")
with open(src, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

# source x class table
tab = Counter((r["class"], r["source"]) for r in rows)
classes = ["Normal", "Lung_Opacity", "Viral Pneumonia"]
srcs = sorted({k[1] for k in tab})
with open(os.path.join(MAN, "source_table_v2.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["class"] + srcs + ["total"])
    for c in classes:
        row = [tab.get((c, s), 0) for s in srcs]
        w.writerow([c] + row + [sum(row)])

# split summary correction
sp = os.path.join(MAN, "split_summary_v2.json")
with open(sp, encoding="utf-8") as f:
    summary = json.load(f)
kept = summary["kept"]
dropped = summary["excluded"]
ambiguous = 287  # one-to-many ambiguous links (verified against link_audit_v2.csv margins)
summary["excluded"] = dropped
summary["excluded_reasons"] = {"cross_class_near_dup_quarantined": dropped}
summary["downgraded_links_not_excluded"] = {
    "count": ambiguous,
    "reason": "ambiguous one-to-many link; kept in dev/calib/test, source set to unknown, no mask",
}
summary["source_counts"] = {s: sum(1 for r in rows if r["source"] == s) for s in srcs if s}
summary["note"] = ("clusters bind md5 dup, same canonical original, pHash<=4 same-class pairs; "
                   "cross-class pHash<=4 rows quarantined; 287 ambiguous links downgraded to unknown source.")
with open(sp, "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=2)

print("kept", kept, "excluded", dropped, "downgraded", ambiguous)
print(json.dumps(summary["source_counts"], ensure_ascii=False))
print(open(os.path.join(MAN, "source_table_v2.csv"), encoding="utf-8").read())