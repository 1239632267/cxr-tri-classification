# 来源异质性专项 · 结果快照（2026-12-09）

协议：dev 2,432 张（frozen_v1 划分，5 折，第 0 次重复），DenseNet121（ImageNet），160×160，AdamW 1e-4，3 epoch，RTX 4060。
指标：macro-AUC（OvR，逐类连续概率），bootstrap 500 次 95% CI。测试集 521 张全程未参与。

| 臂 | 输入 | macro-AUC 均值 ± std | 95% CI | macro-F1 |
| --- | --- | --- | --- | --- |
| A 完整图 | 全图 | 0.9859 ± 0.0050 | [0.9825, 0.9889] | 0.9284 |
| B 仅边缘环 | 外圈 20px（原图尺度），中心置零 | 0.9502 ± 0.0073 | [0.9434, 0.9564] | 0.8458 |
| C 仅肺野 | 官方肺掩膜内（覆盖 dev 85.2%） | 0.9809 ± 0.0035 | [0.9756, 0.9844] | 0.9129 |

跨库迁移（二分类「异常 vs 正常」，单库训练、另一库测试）：
- RSNA（Normal + Lung_Opacity）训练 → Kaggle-CXR 测试：AUC 0.7104（训练 1,336 / 测试 735）
- Kaggle-CXR（Normal + Viral）训练 → RSNA 测试：AUC 0.7539（训练 735 / 测试 1,336）

同类别来源判别（仅 Normal，RSNA 993 vs Kaggle-CXR 135，5 折）：source-AUC 0.5546 ± 0.0373（≈ 随机）。

来源 × 类别（匹配上的 2,952 / 3,475 = 85.0%）：
- Lung_Opacity：RSNA 911，未知 214 → 已链接部分 100% RSNA
- Viral Pneumonia：Kaggle-CXR 913，未知 187 → 已链接部分 100% Kaggle-CXR
- Normal：RSNA 993 + Kaggle-CXR 135，未知 122 → 跨两库

解读（按「支持 / 削弱 / 无法判断」书写）：
- 支持「肺内确有可分信号」：仅肺野仍 0.9809，三类召回均衡。
- 支持「存在强类相关非肺信号」：仅 20px 边缘环 0.9502；Viral 在边缘臂召回 0.97–0.99。
- 削弱「0.98 = 临床泛化能力」：跨库仅 0.71–0.75（且是更容易的二分类任务）。
- 无法判断「模型只看边框」：Normal 内部再区分来源仅 0.555，说明边缘信号不一定是可学习的库级指纹，更可能是版面/留白/标注等类相关差异；且类别与来源 1:1 绑定，留一来源验证在结构上不可行。

产物：
- `cxr-tri/manifests/source_manifest_final.csv`（3,475 行，来源、原始文件名、链接置信度、掩膜可用性）
- `cxr-tri/manifests/source_table.csv`
- `cxr-tri/experiments/{arm_full,arm_border,arm_lung,xfer,src_cls}.json`
- 报告：`胸部X线三分类_来源异质性专项报告_v1.0.docx` / `.pdf`