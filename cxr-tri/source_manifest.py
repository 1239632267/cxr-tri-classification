# -*- coding: utf-8 -*-
"""Source manifest: forensic fingerprint of every local image.

No metadata shipped with the download, so "source" is reconstructed from
encoding fingerprints that survive the re-encode:

  - JPEG quantization table (encoder + quality signature)
  - file size bucket, decoded dimensions, chroma mode
  - pHash / md5 (near-duplicate clusters, already computed by prep.py)
  - border statistics (ring brightness / contrast)

Outputs cxr-tri/manifests/source_manifest.csv and source_by_class.json.
Any column that cannot be recovered (original filename, patient id, mask)
is left empty rather than guessed.
"""
import csv
import hashlib
import json
import os
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

from cxr_config import WS
MAN = WS + r"\cxr-tri\manifests"
CLASSES = ["Normal", "Lung_Opacity", "Viral Pneumonia"]


def quant_sig(im):
    q = getattr(im, "quantization", None)
    if not q:
        return "none"
    parts = []
    for k in sorted(q):
        parts.append(",".join(str(v) for v in q[k]))
    return hashlib.sha1(("|".join(parts)).encode()).hexdigest()[:12]


def border_stats(a, ring=20):
    h, w = a.shape
    m = np.zeros_like(a, dtype=bool)
    m[:ring, :] = m[-ring:, :] = True
    m[:, :ring] = m[:, -ring:] = True
    v = a[m].astype(np.float32)
    return float(v.mean()), float(v.std())


def main():
    rows = []
    with open(os.path.join(MAN, "manifest.csv"), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    out = []
    for i, r in enumerate(rows):
        im = Image.open(r["path"])
        im.load()
        a = np.asarray(im.convert("L"))
        bm, bs = border_stats(a)
        out.append({
            "path": r["path"],
            "class": r["class"],
            "name": r["name"],
            "md5": r["md5"],
            "phash": r["phash"],
            "width": im.size[0],
            "height": im.size[1],
            "mode": im.mode,
            "bytes": os.path.getsize(r["path"]),
            "quant_sig": quant_sig(im),
            "has_exif": bool(im.info.get("exif")),
            "has_dpi": "dpi" in im.info,
            "progressive": bool(im.info.get("progressive")),
            "ring_mean": round(bm, 2),
            "ring_std": round(bs, 2),
            "source": "",
            "mask_available": "",
            "patient_id": "",
        })
        if (i + 1) % 500 == 0:
            print(f"  {i+1}/{len(rows)}", flush=True)

    # provisional source = quant table + size bucket, refined by hand later
    qs = Counter(x["quant_sig"] for x in out)
    main_sigs = [s for s, c in qs.most_common() if c >= 20]
    for x in out:
        bucket = "s" if x["bytes"] < 15000 else ("m" if x["bytes"] < 60000 else "l")
        x["source"] = f"q{x['quant_sig']}-{bucket}"

    cols = list(out[0].keys())
    with open(os.path.join(MAN, "source_manifest.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(out)

    tab = defaultdict(Counter)
    qtab = defaultdict(Counter)
    for x in out:
        tab[x["class"]][x["source"]] += 1
        qtab[x["class"]][x["quant_sig"]] += 1
    summary = {
        "n": len(out),
        "quant_sigs": {k: v for k, v in qs.most_common()},
        "source_count": len({x["source"] for x in out}),
        "source_by_class": {c: dict(tab[c]) for c in CLASSES},
        "quant_by_class": {c: dict(qtab[c]) for c in CLASSES},
        "notes": [
            "source is a forensic fingerprint (jpeg quant table + size bucket), not a verified origin",
            "original filename / patient id / mask columns are empty: not recoverable from this download",
        ],
    }
    with open(os.path.join(MAN, "source_by_class.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(json.dumps({k: summary[k] for k in ("n", "source_count", "quant_sigs")},
                     ensure_ascii=False, indent=2))
    print("sources per class:")
    for c in CLASSES:
        print(" ", c, len(tab[c]), "sources")


if __name__ == "__main__":
    main()