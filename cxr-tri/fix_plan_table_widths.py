# -*- coding: utf-8 -*-
"""Scale the four 17.2cm tables in plan v3.8 down to 16.2cm text width."""
import os
import shutil

from docx import Document
from docx.shared import Cm

from cxr_config import WS
PLAN = os.path.join(WS, "胸部X线三分类项目_进阶技术方案_v3.8.docx")
BACKUP = os.path.join(WS, ".tmp", "pre_width", "胸部X线三分类项目_进阶技术方案_v3.8.docx")

os.makedirs(os.path.dirname(BACKUP), exist_ok=True)
if not os.path.exists(BACKUP):
    shutil.copy2(PLAN, BACKUP)

d = Document(PLAN)
fixed = []
for i, t in enumerate(d.tables):
    widths = [c.width.cm for c in t.rows[0].cells]
    tot = sum(w for w in widths if w)
    if tot <= 16.3:
        continue
    scale = 16.2 / tot
    new = [w * scale if w else None for w in widths]
    for row in t.rows:
        for j, c in enumerate(row.cells):
            if new[j]:
                c.width = Cm(new[j])
    for j, w in enumerate(new):
        if w and j < len(t.columns):
            t.columns[j].width = Cm(w)
    fixed.append((i, round(tot, 2)))
d.save(PLAN)
print("fixed tables:", fixed)
