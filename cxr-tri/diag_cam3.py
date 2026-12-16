# -*- coding: utf-8 -*-
"""Check whether lung masks align with the images (masks should mark darker regions)."""
import csv
import os

import numpy as np
from PIL import Image

from cxr_config import WS
MAN = os.path.join(WS, "cxr-tri", "manifests", "frozen_v2")
from cxr_config import ORIG
SIZE = 160

rows = [r for r in csv.DictReader(open(os.path.join(MAN, "dev_folds_v2.csv"), newline="", encoding="utf-8"))
        if r["mask_available"] == "1"][:200]

inside, outside, good = [], [], 0
for r in rows:
    ocls, obase = r["orig"].split("/")
    mp = os.path.join(ORIG, ocls, "masks", obase + ".png")
    if not os.path.exists(mp):
        continue
    img = np.asarray(Image.open(r["path"]).convert("L").resize((SIZE, SIZE), Image.BILINEAR)).astype(np.float32)
    mk = np.asarray(Image.open(mp).convert("L").resize((SIZE, SIZE), Image.BILINEAR)) > 127
    if mk.mean() < 0.05:
        continue
    inside.append(img[mk].mean()); outside.append(img[~mk].mean()); good += 1

print("n", good)
print("mean intensity inside mask %.1f / outside %.1f" % (np.mean(inside), np.mean(outside)))
print("fraction of cases inside darker: %.2f" % np.mean(np.array(inside) < np.array(outside)))

# also check mask aspect: where is mask centroid vs image centre
cx, cy = [], []
for r in rows[:80]:
    ocls, obase = r["orig"].split("/")
    mp = os.path.join(ORIG, ocls, "masks", obase + ".png")
    mk = np.asarray(Image.open(mp).convert("L").resize((SIZE, SIZE), Image.BILINEAR)) > 127
    ys, xs = np.nonzero(mk)
    cx.append(xs.mean() / SIZE); cy.append(ys.mean() / SIZE)
print("mask centroid x %.3f y %.3f (0.5,0.5 = centre)" % (np.mean(cx), np.mean(cy)))
print("DONE")