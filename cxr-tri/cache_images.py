# -*- coding: utf-8 -*-
"""P4: build the 224x224 cache for dev / calib / test.

Splits come from cxr-tri/manifests:
  dev_folds.csv   (rep 0 rows only, one fold label per image)
  calib.csv
  test_holdout.csv
Writes cxr-tri/cache/{dev,calib,test}_{x,y}.npy as uint8 grayscale.
"""
import csv
import os
import time

import numpy as np
from PIL import Image

from cxr_config import WS
MAN = WS + r"\cxr-tri\manifests"
CACHE = WS + r"\cxr-tri\cache"
SIZE = 224


def load(path):
    im = Image.open(path).convert("L")
    if im.size != (SIZE, SIZE):
        im = im.resize((SIZE, SIZE), Image.BILINEAR)
    return np.asarray(im, dtype=np.uint8)


def rows_of(csv_name, rep=None):
    out = []
    with open(os.path.join(MAN, csv_name), newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if rep is not None and r.get("rep") != str(rep):
                continue
            out.append(r)
    return out


def build(split, rows, pref):
    n = len(rows)
    x = np.zeros((n, SIZE, SIZE), dtype=np.uint8)
    y = np.zeros(n, dtype=np.int64)
    t0 = time.time()
    for i, r in enumerate(rows):
        x[i] = load(r["path"])
        y[i] = int(r["label"])
        if (i + 1) % 500 == 0:
            print(f"  {split} {i+1}/{n} {time.time()-t0:.0f}s", flush=True)
    np.save(os.path.join(CACHE, pref + "_x.npy"), x)
    np.save(os.path.join(CACHE, pref + "_y.npy"), y)
    print(f"[ok] {split}: {x.shape} {time.time()-t0:.0f}s", flush=True)


def main():
    os.makedirs(CACHE, exist_ok=True)
    build("dev", rows_of("dev_folds.csv", rep=0), "dev")
    build("calib", rows_of("calib.csv"), "calib")
    build("test", rows_of("test_holdout.csv"), "test")


if __name__ == "__main__":
    main()