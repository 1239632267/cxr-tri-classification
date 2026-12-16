# -*- coding: utf-8 -*-
"""Give the P13-P16 / P7 / P8 tables in plan v3.8 sensible column proportions."""
import os
import shutil

from docx import Document
from docx.shared import Cm

from cxr_config import WS
PLAN = os.path.join(WS, "胸部X线三分类项目_进阶技术方案_v3.8.docx")
BACKUP = os.path.join(WS, ".tmp", "pre_proportions", "胸部X线三分类项目_进阶技术方案_v3.8.docx")
os.makedirs(os.path.dirname(BACKUP), exist_ok=True)
if not os.path.exists(BACKUP):
    shutil.copy2(PLAN, BACKUP)

# By table order in the plan; 4 columns each, sums to 16.2 cm.
WIDTHS = {
    39: [1.2, 4.0, 8.6, 2.4],   # P13-P16 追加实验
    40: [4.0, 3.4, 3.4, 5.4],   # P7 results
    41: [4.0, 3.4, 3.4, 5.4],   # P8 results
    42: [4.0, 3.4, 5.4, 3.4],   # P8 corruption
}

d = Document(PLAN)
for i, widths in WIDTHS.items():
    t = d.tables[i]
    for row in t.rows:
        for j, c in enumerate(row.cells):
            c.width = Cm(widths[j])
    for j, w in enumerate(widths):
        t.columns[j].width = Cm(w)
    print(i, widths, sum(widths))
d.save(PLAN)
print("saved", PLAN)
