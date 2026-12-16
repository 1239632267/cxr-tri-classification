"""Fill section 7 (结论与限度) of the v1.1 closing report, then re-save."""
import os

from docx import Document
from docx.shared import Pt

from cxr_config import WS
DOC = os.path.join(WS, "胸部X线三分类项目_结题报告_v1.1.docx")

doc = Document(DOC)
ps = doc.paragraphs
i7 = next(i for i, p in enumerate(ps) if p.text.startswith("7  "))
i8 = next(i for i, p in enumerate(ps) if p.text.startswith("8  部署"))
body_src = next(p for p in reversed(ps[:i7]) if p.text.strip())
target = ps[i8]

blocks = [
    "能做：同一来源内三分类的排序与概率估计基本可靠（macro-AUC 0.9851、校准后 ECE 0.0249），"
    "错误集中在 Normal 与 Lung_Opacity 互混（各约 1.5%），Viral 召回 0.9758；协议、折划分与权重都已固定，可复现。",
    "不能做：不能据此宣称模型「看肺」——Grad-CAM 的肺内能量、指向、删除曲线三项都不支持；"
    "不能外推到其他来源或医院（类别与来源 1:1 绑定，跨库迁移只有 0.71–0.75）；数据无患者编号，不能给患者级结论。",
    "未决项：外部独立队列验证（阻塞，无数据）；端到端服务化与前端（只写了部署规则，未实现）；"
    "来源链接低 margin 的敏感性已做，剔除后 AUC 变化 ≤ 0.0001。",
]

for t in blocks:
    p = target.insert_paragraph_before(t)
    p.runs[0].font.size = body_src.runs[0].font.size
    p.runs[0].font.name = body_src.runs[0].font.name
    p.runs[0].bold = False
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.2

doc.save(DOC)
print("ok", len(doc.paragraphs), flush=True)