"""Calibration of the grading models: ECE, reliability diagrams, and ECE after temperature scaling.

Mechanistic prediction, stated before looking at the numbers. The authors' ordinal loss is
    L = sum_i sum_j (p_ij * w_ij)^2 / B      (ClsKL/utils/loss_util.py:54)
with p the softmax output. It multiplies probabilities by distance weights, squares them and sums; there is no log
term and no term rewarding the probability assigned to the true class. It is therefore **not a proper scoring rule**:
its minimiser is not the true conditional distribution, because the loss is reduced by shrinking probability mass on
far-away classes regardless of how likely they are. Cross-entropy is proper, and a proper loss is a necessary (not
sufficient) condition for the network's softmax output to behave like a probability. The prediction is that the
ordinal-loss models are worse calibrated than the cross-entropy models, and that the gap shrinks once a single
temperature is fitted, since temperature scaling removes the simplest form of miscalibration.

Method
- Confidence = max softmax probability; ECE = sum_b (n_b/N) |acc(b) - conf(b)| over 15 equal-width bins on [0,1].
  Also reported: MCE (largest bin gap) and the signed mean (confidence - accuracy), whose sign says over- or
  under-confidence.
- Temperature scaling (Guo et al. 2017): one scalar T minimising validation NLL, applied as softmax(log p / T).
  Predictions files store softmax probabilities, and log p differs from the original logits by a per-row constant,
  which softmax ignores, so this is exact. **T is fitted on the validation fold only and never on test.**
- Temperature scaling cannot change the argmax, so accuracy is identical before and after; only calibration moves.

Inputs:  outputs/runs/<run>/predictions_{val,test}.csv for 11 models (9 of our runs + 2 shipped checkpoints)
Outputs: outputs/tables/T3_calibration.csv, outputs/figures/F3_reliability.png

Usage: python -m src.eval.calibration
"""

import csv
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import minimize_scalar

K, N_BINS = 5, 15
MODELS = [
    ("shipped_wloss1", "outputs/runs/shipped_vgg19_wloss1", "ordinal (matrix unknown)"),
    ("shipped_wloss0", "outputs/runs/shipped_vgg19_wloss0", "cross-entropy"),
    ("wm04_seed0", "outputs/runs/e50a1c6e6461/0", "ordinal wm04"),
    ("wm04_seed1", "outputs/runs/e50a1c6e6461/1", "ordinal wm04"),
    ("wm04_seed2", "outputs/runs/e50a1c6e6461/2", "ordinal wm04"),
    ("wm02_seed0", "outputs/runs/61715240c972/0", "ordinal wm02"),
    ("wm02_seed1", "outputs/runs/61715240c972/1", "ordinal wm02"),
    ("wm02_seed2", "outputs/runs/61715240c972/2", "ordinal wm02"),
    ("ce_seed0", "outputs/runs/7dd7e51fb5d2/0", "cross-entropy"),
    ("ce_seed1", "outputs/runs/7dd7e51fb5d2/1", "cross-entropy"),
    ("ce_seed2", "outputs/runs/7dd7e51fb5d2/2", "cross-entropy"),
]
OUT_CSV, OUT_FIG = "outputs/tables/T3_calibration.csv", "outputs/figures/F3_reliability.png"


def load(path):
    rows = list(csv.DictReader(open(path, newline="")))
    y = np.array([int(r["true_kl"]) for r in rows])
    p = np.array([[float(r[f"p{k}"]) for k in range(K)] for r in rows])
    return y, np.clip(p, 1e-12, 1.0)


def scale(p, T):
    z = np.log(p) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def nll(p, y):
    return float(-np.log(p[np.arange(len(y)), y]).mean())


def fit_temperature(p_val, y_val):
    r = minimize_scalar(lambda T: nll(scale(p_val, T), y_val), bounds=(0.05, 10.0), method="bounded")
    return float(r.x)


def bins(p, y):
    conf, pred = p.max(1), p.argmax(1)
    hit = (pred == y).astype(float)
    edges = np.linspace(0, 1, N_BINS + 1)
    out = []
    for i in range(N_BINS):
        m = (conf > edges[i]) & (conf <= edges[i + 1]) if i else (conf >= 0) & (conf <= edges[1])
        out.append((int(m.sum()), float(hit[m].mean()) if m.any() else np.nan,
                    float(conf[m].mean()) if m.any() else np.nan, edges[i], edges[i + 1]))
    return out, conf, hit


def ece_mce(p, y):
    b, conf, hit = bins(p, y)
    n = len(y)
    gaps = [(cnt / n) * abs(a - c) for cnt, a, c, _, _ in b if cnt]
    mce = max((abs(a - c) for cnt, a, c, _, _ in b if cnt >= 10), default=float("nan"))
    return float(sum(gaps)), float(mce), float(conf.mean() - hit.mean())


def main():
    rows, fig_data = [], {}
    print(f"{'model':<16}{'family':<24}{'T':>6}{'ECE':>8}{'ECE(T)':>9}{'MCE':>8}{'conf-acc':>10}{'acc':>8}")
    for name, run, family in MODELS:
        yv, pv = load(f"{run}/predictions_val.csv")
        yt, pt = load(f"{run}/predictions_test.csv")
        T = fit_temperature(pv, yv)
        pts = scale(pt, T)
        ece, mce, gap = ece_mce(pt, yt)
        ece_t, mce_t, gap_t = ece_mce(pts, yt)
        acc = float((pt.argmax(1) == yt).mean())
        assert abs(acc - float((pts.argmax(1) == yt).mean())) < 1e-12, "temperature changed the argmax"
        print(f"{name:<16}{family:<24}{T:>6.2f}{ece:>8.4f}{ece_t:>9.4f}{mce:>8.3f}{gap:>+10.4f}{acc:>8.4f}")
        fig_data[name] = (bins(pt, yt)[0], bins(pts, yt)[0], family, ece, ece_t)
        for metric, value, detail in [("temperature", T, "fitted on validation only"),
                                      ("ece", ece, f"{N_BINS} equal-width bins"), ("ece_temp_scaled", ece_t, ""),
                                      ("mce", mce, "bins with n>=10"), ("mce_temp_scaled", mce_t, ""),
                                      ("mean_confidence_minus_accuracy", gap, "positive = overconfident"),
                                      ("mean_confidence_minus_accuracy_temp_scaled", gap_t, ""),
                                      ("test_accuracy", acc, "unchanged by temperature scaling"),
                                      ("val_nll", nll(pv, yv), ""), ("val_nll_temp_scaled", nll(scale(pv, T), yv), "")]:
            rows.append(dict(model=name, family=family, metric=metric, value=f"{value:.6f}", detail=detail))
    os.makedirs("outputs/tables", exist_ok=True)
    with open(OUT_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["model", "family", "metric", "value", "detail"])
        w.writeheader(); w.writerows(rows)

    # family means
    print()
    fams = {}
    for name, _, family in MODELS:
        r = {x["metric"]: float(x["value"]) for x in rows if x["model"] == name}
        fams.setdefault(family, []).append((r["ece"], r["ece_temp_scaled"], r["temperature"]))
    for fam, v in fams.items():
        e, et, t = np.array(v).T
        print(f"{fam:<24} n={len(v)}  ECE {e.mean():.4f} +/- {e.std(ddof=1) if len(v)>1 else 0:.4f}"
              f"   ECE(T) {et.mean():.4f}   T {t.mean():.2f}")
    draw(fig_data)
    print(f"\nwrote {OUT_CSV} and {OUT_FIG}")


def draw(fig_data, cell=190, pad=52):
    names = list(fig_data)
    cols, rows_n = 4, -(-len(names) // 4)
    W, H = cols * (cell + pad) + pad, rows_n * (cell + pad + 34) + 60
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    try:
        f = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 13)
        fs = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 11)
    except OSError:
        f = fs = ImageFont.load_default()
    d.text((pad, 16), "Reliability diagrams, test fold. Blue = raw, orange = after temperature scaling (T fitted on validation). "
                      "Dashed = perfect calibration.", fill="black", font=f)
    for i, name in enumerate(names):
        b_raw, b_ts, family, ece, ece_t = fig_data[name]
        x0 = pad + (i % cols) * (cell + pad)
        y0 = 56 + (i // cols) * (cell + pad + 34)
        d.rectangle([x0, y0, x0 + cell, y0 + cell], outline="#999")
        for g in range(1, 5):
            d.line([x0, y0 + g * cell / 5, x0 + cell, y0 + g * cell / 5], fill="#eee")
        for t in range(0, cell, 8):
            d.point((x0 + t, y0 + cell - t), fill="#bbb")
        for b, colour in [(b_raw, (31, 78, 160)), (b_ts, (222, 125, 30))]:
            pts = [(x0 + c * cell, y0 + cell - a * cell) for cnt, a, c, _, _ in b if cnt >= 10]
            if len(pts) > 1:
                d.line(pts, fill=colour, width=2)
            for px, py in pts:
                d.ellipse([px - 2, py - 2, px + 2, py + 2], fill=colour)
        d.text((x0, y0 + cell + 4), name, fill="black", font=f)
        d.text((x0, y0 + cell + 18), f"{family} | ECE {ece:.3f} -> {ece_t:.3f}", fill="#444", font=fs)
    img.save(OUT_FIG)


if __name__ == "__main__":
    main()
