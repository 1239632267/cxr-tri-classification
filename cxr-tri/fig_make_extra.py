"""Extra figures for P7/P8 (PIL only, no matplotlib):
  fig_ablation.png        forest plot of delta macro-AUC with 95% CI, P7 + P8 arms
  fig_corruption_p8.png   P8 arms x (clean + 8 corruptions) OOF accuracy heatmap + mean MRER

Numbers come from cxr-tri/experiments/p7/summary.json, p8/summary.json and
p8/corruption.json. Writes cxr-tri/experiments/figures_extra.json.
"""
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cxr_config import WS
EXP = os.path.join(WS, "cxr-tri", "experiments")
FONT = "C:/Windows/Fonts/msyh.ttc"
FONT_B = "C:/Windows/Fonts/msyhbd.ttc"

P7_ARMS = [
    ("abn", "+ 异常二分类粗头"),
    ("roi", "+ ROI 裁剪（官方掩膜 bbox）"),
    ("full", "全量（ROI + 异常头 + 一致性 + 分割）"),
]
P8_ARMS = [
    ("randaug", "RandAugment"),
    ("fact", "FACT（幅度插值，β=0.1）"),
    ("mixstyle", "MixStyle（denseblock2，p=0.3）"),
]
CORR_ARMS = ["none", "randaug", "fact", "mixstyle"]
ARM_LABEL = {
    "none": "无增强",
    "randaug": "RandAugment",
    "fact": "FACT（幅度插值）",
    "mixstyle": "MixStyle（denseblock2）",
}
ARM_LABEL_2 = {
    "none": "无增强（复用 P6 rep0）",
    "randaug": "RandAugment",
    "fact": "FACT（幅度插值）",
    "mixstyle": "MixStyle（denseblock2，p=0.3）",
}
CONDS = [
    "clean", "gauss_0.02", "gauss_0.05", "gauss_0.10",
    "blur_1", "blur_2", "contrast_0.6", "contrast_1.5", "jpeg_30",
]
COND_LABEL = {
    "clean": "clean",
    "gauss_0.02": "gauss\n0.02",
    "gauss_0.05": "gauss\n0.05",
    "gauss_0.10": "gauss\n0.10",
    "blur_1": "blur\n1",
    "blur_2": "blur\n2",
    "contrast_0.6": "contrast\n0.6",
    "contrast_1.5": "contrast\n1.5",
    "jpeg_30": "jpeg\n30",
}


def font(sz, bold=False):
    try:
        return ImageFont.truetype(FONT_B if bold else FONT, sz)
    except Exception:
        return ImageFont.load_default()


def fmt_signed(v):
    return ("+" if v >= 0 else "-") + "%.4f" % abs(v)


def load_json(name):
    with open(os.path.join(EXP, name), encoding="utf-8") as f:
        return json.load(f)


def draw_ablation(p7, p8):
    Wd, H = 1600, 880
    img = Image.new("RGB", (Wd, H), "white")
    d = ImageDraw.Draw(img)
    f_title, f_sub = font(36, True), font(21)
    f_grp, f_row, f_val, f_ci = font(24, True), font(24), font(22), font(19)
    f_tick, f_note = font(20), font(19)

    d.text((50, 28), "P7 / P8 消融：相对基线的 Δ macro-AUC（dev OOF）", font=f_title, fill=(20, 20, 20))
    d.text((50, 78), "基线：DenseNet121 / P6 rep0；dev n=2,431，rep0 五折 OOF，2,000 次簇 bootstrap 配对重采样",
           font=f_sub, fill=(90, 90, 90))

    left, right = 520, 1080
    lo, hi = -0.007, 0.007

    def X(v):
        return left + (v - lo) / (hi - lo) * (right - left)

    top, bottom = 130, 745
    for tick in [-0.006, -0.004, -0.002, 0.0, 0.002, 0.004, 0.006]:
        x = X(tick)
        d.line([x, top, x, bottom], fill=(232, 232, 232), width=1)
        lab = ("0" if tick == 0 else ("%+0.3f" % tick))
        bb = d.textbbox((0, 0), lab, font=f_tick)
        d.text((x - (bb[2] - bb[0]) / 2, bottom + 12), lab, font=f_tick, fill=(70, 70, 70))
    d.line([X(0), top, X(0), bottom], fill=(110, 110, 110), width=2)
    d.text(((left + right) / 2 - 190, bottom + 48), "Δ macro-AUC（正 = 优于基线）", font=f_tick, fill=(50, 50, 50))

    rows = []
    for arm, label in P7_ARMS:
        a = p7["arms"][arm]["vs_single"]
        rows.append(("P7 " + label, a["delta_macro_auc"], a["ci95"], a["p_boot"], "P7"))
    for arm, label in P8_ARMS:
        a = p8["arms"][arm]["vs_none"]
        rows.append(("P8 " + label, a["delta_macro_auc"], a["ci95"], a["p_boot"], "P8"))

    y_groups = {"P7": (168, 238), "P8": (468, 538)}
    d.text((50, 160), "P7 多任务消融（对照：单任务）", font=f_grp, fill=(31, 56, 100))
    d.text((50, 460), "P8 强正则化消融（对照：无增强）", font=f_grp, fill=(31, 56, 100))
    y = {"P7": 238, "P8": 538}
    for label, delta, ci, p, grp in rows:
        yy = y[grp]
        y[grp] += 70
        d.text((505, yy - 13), label, font=f_row, fill=(30, 30, 30), anchor="rm")
        x0, x1 = X(ci[0]), X(ci[1])
        d.line([x0, yy, x1, yy], fill=(74, 111, 165), width=5)
        for xe in (x0, x1):
            d.line([xe, yy - 8, xe, yy + 8], fill=(74, 111, 165), width=3)
        xp = X(delta)
        d.ellipse([xp - 9, yy - 9, xp + 9, yy + 9], fill=(31, 56, 100), outline="white", width=2)
        d.text((1110, yy - 24), "Δ %s  (p=%.3f)" % (fmt_signed(delta), p), font=f_val, fill=(30, 30, 30))
        d.text((1110, yy + 4), "95%% CI [%s, %s]" % (fmt_signed(ci[0]), fmt_signed(ci[1])),
               font=f_ci, fill=(95, 95, 95))

    d.text((50, 832), "所有 6 臂的 95% CI 均包含 0；未做多重比较校正，仅作描述性比较。",
           font=f_note, fill=(90, 90, 90))
    pth = os.path.join(EXP, "fig_ablation.png")
    img.save(pth)
    return {"path": pth, "rows": [{"label": r[0], "delta": r[1], "ci": r[2], "p": r[3]} for r in rows]}


def draw_corruption(p8c):
    Wd, H = 1700, 780
    img = Image.new("RGB", (Wd, H), "white")
    d = ImageDraw.Draw(img)
    f_title, f_sub = font(36, True), font(22)
    f_col, f_row, f_cell = font(21), font(21), font(23, True)
    f_note, f_val = font(18), font(21)

    d.text((50, 26), "P8 各臂在 clean 与 8 种 corruption 下的 dev OOF accuracy",
           font=f_title, fill=(20, 20, 20))
    d.text((50, 76), "dev n=2,431，rep0 五折 OOF；MRER = 各 corruption 相对 clean 的错误率增幅均值，越低越好",
           font=f_sub, fill=(90, 90, 90))

    left, top, cw, ch = 360, 172, 98, 104
    for j, c in enumerate(CONDS):
        lines = COND_LABEL[c].split("\n")
        for li, ln in enumerate(lines):
            bb = d.textbbox((0, 0), ln, font=f_col)
            d.text((left + j * cw + (cw - (bb[2] - bb[0])) / 2, 104 + li * 24), ln, font=f_col,
                   fill=(40, 40, 40))
    for i, arm in enumerate(CORR_ARMS):
        yy = top + i * ch
        d.text((345, yy + ch / 2 - 14), ARM_LABEL_2[arm], font=f_row, fill=(30, 30, 30), anchor="rm")
        mrer = p8c[arm]["summary"]["mean_mrer"]
        d.text((345, yy + ch / 2 + 14), "平均 MRER %.2f" % mrer, font=f_note, fill=(110, 110, 110), anchor="rm")
        for j, c in enumerate(CONDS):
            v = p8c[arm][c]["accuracy"]
            t = (v - 0.30) / 0.70
            t = float(np.clip(t, 0, 1))
            base = np.array([242, 247, 255], float)
            blue = np.array([24, 58, 106], float)
            col = tuple(int(x) for x in (base * (1 - t) + blue * t))
            x0 = left + j * cw
            d.rectangle([x0, yy, x0 + cw, yy + ch], fill=col, outline="white", width=3)
            txt = "%.1f" % (v * 100)
            bb = d.textbbox((0, 0), txt, font=f_cell)
            d.text((x0 + (cw - (bb[2] - bb[0])) / 2, yy + (ch - (bb[3] - bb[1])) / 2 - 6),
                   txt, font=f_cell, fill="white" if t > 0.62 else (20, 20, 20))

    # right panel: mean MRER bars
    x0, x1 = 1380, 1610
    d.text((1340, 104), "平均 MRER（越低越好）", font=font(22, True), fill=(40, 40, 40))
    for i, arm in enumerate(CORR_ARMS):
        yy = top + i * ch
        mrer = p8c[arm]["summary"]["mean_mrer"]
        w = (mrer / 3.0) * (x1 - x0)
        cy = yy + ch / 2
        d.rectangle([x0, cy - 15, x1, cy + 15], fill=(242, 242, 242), outline=None)
        d.rectangle([x0, cy - 15, x0 + w, cy + 15], fill=(74, 111, 165))
        d.text((x0 + w + 8, cy - 10), "%.2f" % mrer, font=f_val, fill=(30, 30, 30))

    d.text((50, 646), "蓝色越深 accuracy 越高（标注为 %）；9 种输入条件 = clean + 8 种 corruption，"
                      "clean 不计入平均 MRER。该矩阵为同一脚本重算，仅作横向比较，未对差做显著性检验。",
           font=f_note, fill=(95, 95, 95))
    pth = os.path.join(EXP, "fig_corruption_p8.png")
    img.save(pth)
    return {"path": pth}


def main():
    p7 = load_json(os.path.join("p7", "summary.json"))
    p8 = load_json(os.path.join("p8", "summary.json"))
    p8c = load_json(os.path.join("p8", "corruption.json"))
    res = {
        "ablation": draw_ablation(p7, p8),
        "corruption_p8": draw_corruption(p8c),
    }
    with open(os.path.join(EXP, "figures_extra.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


if __name__ == "__main__":
    main()
