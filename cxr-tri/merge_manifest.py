# -*- coding: utf-8 -*-
"""Merge forensic source_manifest with original-library links -> source_manifest_final.csv"""
import csv
import os

from cxr_config import WS
MAN = WS + r"\cxr-tri\manifests"


def main():
    link = {}
    with open(os.path.join(MAN, "orig_link.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            link[r["local"]] = r
    rows = []
    with open(os.path.join(MAN, "source_manifest.csv"), newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        cols = rd.fieldnames
        for r in rd:
            key = f"{r['class']}/{r['name']}"
            l = link.get(key)
            r["source_url"] = l["url"] if l else ""
            r["source_lib"] = ("rsna" if l and "rsna-pneumonia" in l["url"] else
                               "kaggle_cxr" if l and "chest-xray-pneumonia" in l["url"] else
                               "sirm" if l and "sirm" in l["url"] else
                               "unknown")
            r["orig_name"] = l["original"] if l else ""
            r["link_hamming"] = l["hamming"] if l else ""
            r["link_corr"] = l["corr"] if l else ""
            r["link_status"] = "linked" if l else "unlinked"
            r["mask_from_orig"] = "1" if l else "0"
            rows.append(r)
    cols = cols + ["source_url", "source_lib", "orig_name", "link_hamming", "link_corr",
                   "link_status", "mask_from_orig"]
    out = os.path.join(MAN, "source_manifest_final.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader(); w.writerows(rows)
    from collections import Counter
    c = Counter((r["source_lib"], r["class"]) for r in rows)
    linked = sum(1 for r in rows if r["link_status"] == "linked")
    print("rows", len(rows), "linked", linked, f"({100*linked/len(rows):.1f}%)")
    for (s, cl), n in sorted(c.items()):
        print(f"  {s:12s} {cl:16s} {n}")
    print("saved", out)


if __name__ == "__main__":
    main()