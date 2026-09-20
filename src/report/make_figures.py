"""Generate the six manuscript figures from committed predictions and output tables.

Every figure is drawn with Pillow: matplotlib could not be installed on the machine these runs were done on.
Inputs are the committed `outputs/runs/*/predictions_*.csv` files and `outputs/tables/*.csv`; Figures 5 and 6 also
need `data/interim/kneeKL224` (run `make data`) and, for Figure 6's right panel, the existing Grad-CAM figure.

Outputs: outputs/figures/manuscript/Fig{1..6}_*.png

Figure 6's left panel annotates a radiograph with the regions KL grading reads. Those annotations are drawn at
fixed, hand-chosen coordinates: they are an illustration of where a reader looks, not a segmentation, not a
measurement, and not derived from any model output.

Usage: python -m src.report.make_figures
"""

import csv
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT = "outputs/figures/manuscript"
ARMS = {"wm04": "outputs/runs/e50a1c6e6461", "wm02": "outputs/runs/61715240c972", "ce": "outputs/runs/7dd7e51fb5d2"}
SHIPPED = {"shipped_ordinal": "outputs/runs/shipped_vgg19_wloss1", "shipped_ce": "outputs/runs/shipped_vgg19_wloss0"}
COLOUR = {"wm04": (31, 78, 160), "wm02": (44, 140, 110), "ce": (222, 125, 30),
          "shipped_ordinal": (90, 60, 150), "shipped_ce": (150, 90, 40)}
LABEL = {"wm04": "ordinal wm04", "wm02": "ordinal wm02", "ce": "cross-entropy",
         "shipped_ordinal": "released ordinal", "shipped_ce": "released cross-entropy"}
PUBLISHED = [(0.6969, "Chen et al. 69.69%"), (0.7023, "DenseNet-161-ORM 70.23%"), (0.7174, "OsteoHRNet 71.74%")]
SUPPORT = {0: 639, 1: 296, 2: 447, 3: 223, 4: 51}


def font(sz, bold=False):
    p = "/System/Library/Fonts/Supplemental/Arial%s.ttf" % (" Bold" if bold else "")
    try:
        return ImageFont.truetype(p, sz)
    except OSError:
        return ImageFont.load_default()


F, FB, FS = font(14), font(15, True), font(12)


def preds(run, split="test"):
    rows = sorted(csv.DictReader(open(f"{run}/predictions_{split}.csv", newline="")), key=lambda r: r["image"])
    return (np.array([int(r["true_kl"]) for r in rows]), np.array([int(r["pred_kl"]) for r in rows]),
            np.array([[float(r[f"p{k}"]) for k in range(5)] for r in rows]), [r["image"] for r in rows])


def all_runs():
    out = {}
    for arm, base in ARMS.items():
        for s in range(3):
            out[f"{arm}_seed{s}"] = (arm, *preds(f"{base}/{s}")[:2])
    for name, base in SHIPPED.items():
        out[name] = (name, *preds(base)[:2])
    return out


def canvas(w, h, title, subtitle=None):
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    d.text((26, 18), title, fill="black", font=FB)
    if subtitle:
        d.text((26, 40), subtitle, fill="#555", font=FS)
    return img, d


def axis(d, x0, y0, w, h, xlo, xhi, ticks, fmt="{:.2f}"):
    d.line([x0, y0 + h, x0 + w, y0 + h], fill="#333", width=2)
    for t in ticks:
        x = x0 + (t - xlo) / (xhi - xlo) * w
        d.line([x, y0 + h, x, y0 + h + 5], fill="#333")
        d.text((x - 16, y0 + h + 8), fmt.format(t), fill="#333", font=FS)


# ---------------------------------------------------------------- Figure 1
def fig1():
    runs = all_runs()
    acc = {k: float((t == p).mean()) for k, (_, t, p) in runs.items() if not k.startswith("shipped")}
    W, H, x0, y0, w, h = 1120, 540, 90, 120, 940, 230
    xlo, xhi = 0.655, 0.725
    img, d = canvas(W, H, "Figure 1. Measured training variance against published margins on this benchmark",
                    "Nine runs of VGG-19 on the 1,656-image test fold; three single-number published results on the same fold")
    axis(d, x0, y0, w, h, xlo, xhi, [0.66, 0.67, 0.68, 0.69, 0.70, 0.71, 0.72], "{:.2f}")
    d.text((x0 + w // 2 - 40, y0 + h + 30), "test accuracy", fill="#333", font=F)
    X = lambda a: x0 + (a - xlo) / (xhi - xlo) * w
    for i, (val, lab) in enumerate(PUBLISHED):          # stagger labels: the first two are 0.54 pt apart
        dy = [-52, -34, -52][i]
        d.line([X(val), y0 + dy + 14, X(val), y0 + h], fill="#b03030", width=2)
        tw = d.textlength(lab, font=FS)
        d.text((min(X(val) - tw / 2, W - tw - 10), y0 + dy), lab, fill="#b03030", font=FS)
    for i, arm in enumerate(["wm04", "wm02", "ce"]):
        yc = y0 + 42 + i * 70
        vals = [acc[f"{arm}_seed{s}"] for s in range(3)]
        m, sd = float(np.mean(vals)), float(np.std(vals, ddof=1))
        d.text((x0 - 66, yc - 8), LABEL[arm], fill="black", font=FS)
        d.line([X(m - sd), yc, X(m + sd), yc], fill=COLOUR[arm], width=3)
        for e in (m - sd, m + sd):
            d.line([X(e), yc - 6, X(e), yc + 6], fill=COLOUR[arm], width=3)
        for v in vals:
            d.ellipse([X(v) - 5, yc - 5, X(v) + 5, yc + 5], fill=COLOUR[arm], outline="white")
        d.polygon([(X(m), yc - 10), (X(m) + 9, yc), (X(m), yc + 10), (X(m) - 9, yc)], fill=COLOUR[arm])
        d.text((X(m) - 34, yc + 14), f"{m:.4f} ± {sd:.4f}", fill=COLOUR[arm], font=FS)
    # scale comparison in its own strip below the axis: the published margin against one seed SD, same x-scale
    strip = y0 + h + 62
    d.text((26, strip - 22), "scale comparison, same axis:", fill="#333", font=FS)
    d.line([X(0.6969), strip, X(0.7023), strip], fill="#b03030", width=6)
    d.text((X(0.6969) - 10, strip + 10), "0.54 pt: margin between the first two published results", fill="#b03030", font=FS)
    sx = X(0.6700)
    d.line([sx, strip, sx + (X(0.6783) - X(0.6700)), strip], fill="#333", width=6)
    d.text((sx - 10, strip + 10), "0.83 pt: one pooled seed SD (this study)", fill="#333", font=FS)
    d.text((26, H - 30), "The margin between the first two published results is smaller than one SD of the training "
                         "procedure. None of the three reports repeated runs.", fill="#555", font=FS)
    img.save(f"{OUT}/Fig1_variance_vs_published.png")


# ---------------------------------------------------------------- Figure 2
def fig2():
    W, H, x0, y0, w, h = 900, 470, 100, 110, 700, 250
    img, d = canvas(W, H, "Figure 2. Error-distance distribution by loss function",
                    "Three matched seeds per arm; points are individual seeds, bars are the pooled proportion")
    data = {}
    for arm in ["wm04", "ce"]:
        per = []
        for s in range(3):
            t, p = preds(f"{ARMS[arm]}/{s}")[:2]
            dist = np.abs(p - t)
            err = dist[dist > 0]
            per.append([float((err == k).mean()) for k in (1, 2, 3, 4)])
        data[arm] = np.array(per)
    ymax = 0.9
    d.line([x0, y0, x0, y0 + h], fill="#333", width=2)
    for g in range(0, 10, 2):
        yy = y0 + h - g / 10 / ymax * h
        d.line([x0 - 5, yy, x0 + w, yy], fill="#eee")
        d.text((x0 - 44, yy - 7), f"{g/10:.1f}", fill="#333", font=FS)
    d.text((x0 - 74, y0 - 26), "share of errors", fill="#333", font=FS)
    for gi, dist in enumerate([1, 2, 3, 4]):
        gx = x0 + 40 + gi * 165
        for ai, arm in enumerate(["wm04", "ce"]):
            vals = data[arm][:, gi]
            m = float(vals.mean())
            bx = gx + ai * 56
            d.rectangle([bx, y0 + h - m / ymax * h, bx + 46, y0 + h], fill=COLOUR[arm] + (0,) if False else COLOUR[arm])
            for v in vals:
                d.ellipse([bx + 18, y0 + h - v / ymax * h - 4, bx + 28, y0 + h - v / ymax * h + 6],
                          fill="white", outline="#222")
            d.text((bx + 2, y0 + h - m / ymax * h - 18), f"{m:.3f}", fill="#222", font=FS)
        d.text((gx + 30, y0 + h + 10), f"|d| = {dist}", fill="#333", font=F)
    for ai, arm in enumerate(["wm04", "ce"]):
        d.rectangle([x0 + 440, 60 + ai * 20, x0 + 462, 76 + ai * 20], fill=COLOUR[arm])
        d.text((x0 + 470, 58 + ai * 20), LABEL[arm], fill="black", font=FS)
    d.text((26, H - 52), "Distant errors (|d| ≥ 2): ordinal 13.1% of errors, cross-entropy 24.1%; paired difference "
                         "−0.1107 [−0.1794, −0.0420], p = 0.020.", fill="#555", font=FS)
    d.text((26, H - 32), "Total error count is essentially unchanged (503 vs 509 in seed 0).", fill="#555", font=FS)
    img.save(f"{OUT}/Fig2_error_distance.png")


# ---------------------------------------------------------------- Figure 3
def fig3():
    runs = all_runs()
    W, H, x0, y0, w, rowh = 1060, 520, 150, 120, 800, 62
    img, d = canvas(W, H, "Figure 3. Per-class recall across all eleven evaluated models",
                    "Nine runs from this study plus the two checkpoints distributed with the original release")
    xlo, xhi = 0.0, 1.0
    X = lambda v: x0 + (v - xlo) / (xhi - xlo) * w
    for g in range(5):
        yc = y0 + g * rowh
        d.line([x0, yc + 26, x0 + w, yc + 26], fill="#eee", width=1)
        d.text((26, yc + 16), f"KL{g}   n = {SUPPORT[g]}", fill="black", font=F)
        for name, (arm, t, p) in runs.items():
            m = t == g
            r = float((p[m] == g).mean())
            shipped = name.startswith("shipped")
            c = COLOUR[arm if not shipped else name]
            if shipped:
                d.polygon([(X(r), yc + 18), (X(r) + 8, yc + 26), (X(r), yc + 34), (X(r) - 8, yc + 26)],
                          fill=c, outline="black")
            else:
                d.ellipse([X(r) - 5, yc + 21, X(r) + 5, yc + 31], fill=c, outline="white")
    axis(d, x0, y0 - 40, w, 5 * rowh + 20, xlo, xhi, [0, 0.2, 0.4, 0.6, 0.8, 1.0], "{:.1f}")
    d.text((x0 + w // 2 - 20, y0 + 5 * rowh + 34), "recall", fill="#333", font=F)
    lx = x0 + 30
    for i, (k, lab) in enumerate([("wm04", "ordinal wm04"), ("wm02", "ordinal wm02"), ("ce", "cross-entropy")]):
        d.ellipse([lx + i * 175, 62, lx + i * 175 + 10, 72], fill=COLOUR[k], outline="white")
        d.text((lx + i * 175 + 16, 58), lab, fill="black", font=FS)
    d.polygon([(lx + 530, 67), (lx + 538, 62), (lx + 546, 67), (lx + 538, 72)], fill=COLOUR["shipped_ordinal"], outline="black")
    d.text((lx + 552, 58), "released checkpoints (diamonds)", fill="black", font=FS)
    d.text((26, H - 26), "KL1 recall spans 0.125–0.389 across all eleven models. KL4 (n = 51) is volatile and in one run "
                         "falls below that run's KL1.", fill="#555", font=FS)
    img.save(f"{OUT}/Fig3_per_class_recall.png")


# ---------------------------------------------------------------- Figure 4
def fig4():
    cal = {}
    for r in csv.DictReader(open("outputs/tables/T3_calibration.csv")):
        cal.setdefault(r["model"], {})[r["metric"]] = float(r["value"])
    reps = [("wm04_seed0", "outputs/runs/e50a1c6e6461/0", "wm04"), ("wm02_seed0", "outputs/runs/61715240c972/0", "wm02"),
            ("ce_seed0", "outputs/runs/7dd7e51fb5d2/0", "ce")]
    W, H, side, gap = 1000, 620, 380, 70
    img, d = canvas(W, H, "Figure 4. Reliability diagrams before and after temperature scaling",
                    "One representative run per arm, test fold, n = 1,656; 15 equal-width confidence bins")
    def curve(pr, y):
        conf, hit = pr.max(1), None
        return conf
    for panel, scaled in enumerate([False, True]):
        px = 70 + panel * (side + gap)
        py = 110
        d.rectangle([px, py, px + side, py + side], outline="#999")
        d.text((px, py - 22), "after temperature scaling" if scaled else "raw", fill="black", font=F)
        for t in range(0, side, 7):
            d.point((px + t, py + side - t), fill="#bbb")
        for name, run, arm in reps:
            t, p, prob, _ = preds(run)
            if scaled:
                T = cal[name]["temperature"]
                z = np.log(np.clip(prob, 1e-12, 1)) / T
                z -= z.max(1, keepdims=True)
                prob = np.exp(z) / np.exp(z).sum(1, keepdims=True)
            conf, pred = prob.max(1), prob.argmax(1)
            hit = (pred == t).astype(float)
            edges = np.linspace(0, 1, 16)
            pts = []
            for i in range(15):
                m = (conf > edges[i]) & (conf <= edges[i + 1])
                if m.sum() >= 10:
                    pts.append((px + float(conf[m].mean()) * side, py + side - float(hit[m].mean()) * side))
            if len(pts) > 1:
                d.line(pts, fill=COLOUR[arm], width=2)
            for x, y in pts:
                d.ellipse([x - 3, y - 3, x + 3, y + 3], fill=COLOUR[arm])
        d.text((px + side // 2 - 34, py + side + 8), "confidence →", fill="#333", font=FS)
    for i, (name, _, arm) in enumerate(reps):
        ly = 540 + i * 20
        d.line([70, ly, 100, ly], fill=COLOUR[arm], width=3)
        d.text((110, ly - 8), f"{LABEL[arm]}: ECE {cal[name]['ece']:.3f} → {cal[name]['ece_temp_scaled']:.3f}, "
                              f"T = {cal[name]['temperature']:.2f}", fill="black", font=FS)
    d.text((26, H - 24), "Raw ECE does not differ between arms (p = 0.737). After scaling, ordinal models retain more "
                         "error (0.0491 vs 0.0317, p = 0.029); reported as hypothesis-generating.", fill="#555", font=FS)
    img.save(f"{OUT}/Fig4_reliability.png")


# ---------------------------------------------------------------- Figure 5
def fig5():
    panels = [("Released ordinal", "outputs/runs/shipped_vgg19_wloss1"), ("Released cross-entropy", "outputs/runs/shipped_vgg19_wloss0"),
              ("This study: ordinal wm04, seed 0", "outputs/runs/e50a1c6e6461/0"),
              ("This study: cross-entropy, seed 0", "outputs/runs/7dd7e51fb5d2/0")]
    cell, pad, top = 64, 66, 130
    W = pad + 2 * (5 * cell + pad + 40)
    H = top + 2 * (5 * cell + 76)
    img, d = canvas(W, H, "Figure 5. Confusion matrices on the 1,656-image test fold",
                    "Rows: reference KL grade. Columns: predicted. Common colour scale (row-normalised shading, counts printed)")
    for i, (name, run) in enumerate(panels):
        t, p = preds(run)[:2]
        c = np.bincount(t * 5 + p, minlength=25).reshape(5, 5)
        rown = c / c.sum(1, keepdims=True)
        x0 = pad + (i % 2) * (5 * cell + pad + 40)
        y0 = top + (i // 2) * (5 * cell + 76)
        d.text((x0, y0 - 24), name, fill="black", font=F)
        for r in range(5):
            d.text((x0 - 20, y0 + r * cell + cell // 2 - 7), str(r), fill="#333", font=FS)
            for cc in range(5):
                v = rown[r, cc]
                shade = tuple(int(255 - v * (255 - ch)) for ch in (8, 81, 156))
                d.rectangle([x0 + cc * cell, y0 + r * cell, x0 + (cc + 1) * cell - 1, y0 + (r + 1) * cell - 1],
                            fill=shade, outline="white")
                d.text((x0 + cc * cell + cell // 2 - 12, y0 + r * cell + cell // 2 - 7), str(int(c[r, cc])),
                       fill="white" if v > 0.5 else "#222", font=FS)
        for cc in range(5):
            d.text((x0 + cc * cell + cell // 2 - 4, y0 + 5 * cell + 6), str(cc), fill="#333", font=FS)
        acc = float((t == p).mean())
        d.text((x0, y0 + 5 * cell + 26), f"accuracy {acc:.4f}   KL1 recall {float((p[t==1]==1).mean()):.3f}",
               fill="#555", font=FS)
    d.text((26, H - 26), "Mass concentrates on and adjacent to the diagonal in all four models; the KL1 row is diffuse "
                         "in every case.", fill="#555", font=FS)
    img.save(f"{OUT}/Fig5_confusion_matrices.png")


# ---------------------------------------------------------------- Figure 6
def fig6():
    src = "outputs/figures/F4_gradcam_kl1.png"
    # pick a KL2 test image (clear joint-space narrowing and osteophytes) from the committed predictions
    rows = sorted(csv.DictReader(open("outputs/runs/shipped_vgg19_wloss1/predictions_test.csv", newline="")),
                  key=lambda r: r["image"])
    kl2 = [r["image"] for r in rows if int(r["true_kl"]) == 2 and int(r["pred_kl"]) == 2]
    ref_img = os.path.join("data/interim", kl2[0].split("ClsKLData/")[1])
    if not os.path.exists(ref_img):
        print(f"  Fig 6: {ref_img} missing (run `make data` to extract images); skipping")
        return
    left = Image.open(ref_img).convert("RGB").resize((420, 420), Image.LANCZOS)
    gc = Image.open(src) if os.path.exists(src) else None
    lw, gap = 470, 40
    gw = min(gc.width, 1180) if gc else 0
    scale = (gw / gc.width) if gc else 1
    gh = int(gc.height * scale) if gc else 0
    W = lw + gap + gw + 40
    H = max(660, 210 + gh)
    img, d = canvas(W, H, "Figure 6. Radiographic basis of KL grading, with model attention on KL1 cases",
                    "Left: annotated test-fold radiograph. Right: Grad-CAM for eight KL1 knees, one ordinal and one cross-entropy checkpoint")
    img.paste(left, (30, 120))
    x0, y0 = 30, 120
    def arrow(p1, p2, text, tx, ty):
        d.line([p1, p2], fill=(230, 170, 30), width=3)
        d.ellipse([p2[0] - 4, p2[1] - 4, p2[0] + 4, p2[1] + 4], fill=(230, 170, 30))
        d.text((tx, ty), text, fill=(150, 95, 0), font=FS)
    arrow((x0 + 12, y0 + 150), (x0 + 118, y0 + 214), "joint space, one compartment", x0 - 4, y0 + 136)
    arrow((x0 + 400, y0 + 150), (x0 + 300, y0 + 210), "joint space, other compartment", x0 + 236, y0 + 136)
    arrow((x0 + 20, y0 + 330), (x0 + 128, y0 + 248), "marginal osteophyte site", x0 - 4, y0 + 344)
    arrow((x0 + 400, y0 + 330), (x0 + 296, y0 + 252), "subchondral bone", x0 + 300, y0 + 344)
    d.rectangle([x0, y0, x0 + 420, y0 + 420], outline="#999")
    for i, line in enumerate([
            "Annotations are at fixed hand-chosen coordinates, to show the regions a reader inspects.",
            "They are not segmentations, not measured, and not derived from any model output.",
            "Which compartment is medial depends on the knee's side, so the two are left unnamed."]):
        d.text((30, y0 + 432 + i * 17), line, fill="#777", font=FS)
    if gc:
        img.paste(gc.resize((gw, gh), Image.LANCZOS), (lw + gap, 120))
    d.text((26, H - 30), "Attention concentrates on the joint space in both models, including on misgraded cases. "
                         "Qualitative only: no region-overlap statistic is computable.", fill="#555", font=FS)
    img.save(f"{OUT}/Fig6_radiographic_basis_and_attention.png")


def main():
    os.makedirs(OUT, exist_ok=True)
    for fn in (fig1, fig2, fig3, fig4, fig5, fig6):
        fn()
        print(f"  {fn.__name__} done")
    print(f"wrote figures to {OUT}/")


if __name__ == "__main__":
    main()
