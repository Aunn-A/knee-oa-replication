"""Evaluate the authors' shipped VGG-19 wloss=1 checkpoint on val and test with the ported loader and metrics.

Inputs:  outputs/runs/shipped_vgg19_wloss1/state_dict.pt (from src/eval/load_shipped_checkpoint.py; loaded weights_only=True)
         data/interim/kneeKL224 (src/data/extract_kneekl224.py), data/processed/manifests
Outputs: outputs/runs/shipped_vgg19_wloss1/predictions_{val,test}.csv  image, patient_id, laterality, true_kl, pred_kl, p0..p4
         outputs/runs/shipped_vgg19_wloss1/env.json
         outputs/tables/T1_shipped_vgg19_eval.csv
         outputs/figures/F1_shipped_confusion_matrix.png

Each split is run through the model once. All metrics below are computed from the saved predictions.

Metrics:
- accuracy, MSE: the ported authors' path, src.eval.metrics.confusion_metrics (eval_eng.py:38-42), exactly
  what wrote the checkpoint filename. MAE = ordinal_mse(C, poly_num=1). A 5x5 shape is asserted so the
  shrinkage issue (PORTING_NOTES DC1) cannot apply.
- QWK, macro-F1, per-class precision/recall/F1: computed from a fixed 5x5 confusion matrix (labels 0-4),
  cross-checked against scikit-learn.
- 95% CIs: percentile bootstrap, 2,000 resamples of PATIENTS with replacement (both knees move together),
  seed 1234, always a fixed 5x5 matrix. Unstratified; preliminary to Stage 5's stratified bootstrap.
  These are sampling CIs for this one checkpoint; they carry no training/seed variance (the original had no seed).

Usage: python -m src.eval.eval_shipped
       python -m src.eval.eval_shipped --run outputs/runs/shipped_vgg19_wloss0 --suffix _wloss0 \
           --splits test --claims 0.674,0.693,0.497 --no-paper
"""

import argparse
import csv
import json
import os
import platform
from types import SimpleNamespace

import numpy as np
import sklearn
import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import cohen_kappa_score, f1_score, precision_recall_fscore_support

from src.data.loader import data_load
from src.eval.metrics import confusion_metrics, ordinal_mse
from src.models.build import cls_model
from src.utils.seeding import seed_everything

K = 5
LABELS = list(range(K))
PAPER_VALUES = {"test": {"accuracy": 0.697, "mae": 0.344}}  # [ABS]
N_BOOT, BOOT_SEED = 2000, 1234



def draw_confusion_png(c, m, ci, path, cell=86, title="Shipped VGG-19 wloss=1 checkpoint"):
    """Counts and row-normalised panels, drawn with Pillow (matplotlib could not be installed)."""
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 18)
        small = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial.ttf", 15)
    except OSError:
        font = small = ImageFont.load_default()
    rown = c / c.sum(1, keepdims=True)
    left, top, gap = 90, 120, 120
    W = max(left + 2 * K * cell + gap + 40, 1060)
    H = top + K * cell + 70
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.text((20, 15), f"{title}, test n={int(c.sum()):,}", fill="black", font=font)
    d.text((20, 45), f"accuracy {m['accuracy']:.3f} [95% CI {ci['accuracy'][0]:.3f}, {ci['accuracy'][1]:.3f}]   "
                     f"MAE {m['mae']:.3f} [{ci['mae'][0]:.3f}, {ci['mae'][1]:.3f}]   "
                     f"MSE {m['mse']:.3f} [{ci['mse'][0]:.3f}, {ci['mse'][1]:.3f}]   "
                     f"QWK {m['qwk']:.3f} [{ci['qwk'][0]:.3f}, {ci['qwk'][1]:.3f}]", fill="black", font=small)
    for panel, (title, fmt) in enumerate([("Counts", "{:d}"), ("Row-normalised (recall)", "{:.2f}")]):
        x0 = left + panel * (K * cell + gap)
        d.text((x0, top - 30), title, fill="black", font=font)
        for i in range(K):
            d.text((x0 - 30, top + i * cell + cell // 2 - 10), str(i), fill="black", font=font)
            for j in range(K):
                v = rown[i, j]
                shade = tuple(int(255 - v * (255 - t)) for t in (8, 81, 156))
                d.rectangle([x0 + j * cell, top + i * cell, x0 + (j + 1) * cell - 1, top + (i + 1) * cell - 1],
                            fill=shade, outline="white")
                txt = fmt.format(int(c[i, j])) if panel == 0 else fmt.format(v)
                tw = d.textlength(txt, font=font)
                d.text((x0 + j * cell + (cell - tw) / 2, top + i * cell + cell // 2 - 10), txt,
                       fill="white" if v > 0.5 else "black", font=font)
        for j in range(K):
            d.text((x0 + j * cell + cell // 2 - 5, top + K * cell + 6), str(j), fill="black", font=font)
        d.text((x0 + K * cell // 2 - 65, top + K * cell + 36), "Predicted KL grade", fill="black", font=small)
    d.text((8, top - 28), "True KL", fill="black", font=small)
    img.save(path)

def predict(model, loader, device):
    names, targets, probs = [], [], []
    with torch.no_grad():
        for x, y, fnames in loader:
            logits = model(x.to(device))
            probs.append(torch.softmax(logits, dim=1).cpu().double().numpy())
            targets += y.tolist()
            names += list(fnames)
    return names, np.array(targets), np.concatenate(probs)


def cm_fixed(y, p):
    return np.bincount(y * K + p, minlength=K * K).reshape(K, K)


def metrics_from_cm(c):
    n = c.sum()
    d = np.abs(np.subtract.outer(np.arange(K), np.arange(K)))
    out = {"accuracy": np.trace(c) / n, "mae": (c * d).sum() / n, "mse": (c * d ** 2).sum() / n}
    w = d ** 2 / (K - 1) ** 2
    expected = np.outer(c.sum(1), c.sum(0)) / n
    out["qwk"] = 1 - (w * c).sum() / (w * expected).sum()
    tp = np.diag(c).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(c.sum(0) > 0, tp / c.sum(0), 0.0)
        rec = np.where(c.sum(1) > 0, tp / c.sum(1), 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    out["macro_f1"] = f1.mean()
    for k in range(K):
        out[f"precision_kl{k}"], out[f"recall_kl{k}"], out[f"f1_kl{k}"] = prec[k], rec[k], f1[k]
    return out


def bootstrap(y, p, patients):
    uniq = np.unique(patients)
    idx_of = {u: np.flatnonzero(patients == u) for u in uniq}
    rng = np.random.default_rng(BOOT_SEED)
    draws = []
    for _ in range(N_BOOT):
        pick = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([idx_of[u] for u in pick])
        draws.append(metrics_from_cm(cm_fixed(y[idx], p[idx])))
    return {m: (np.percentile([d[m] for d in draws], 2.5), np.percentile([d[m] for d in draws], 97.5))
            for m in draws[0]}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data_dir", default="data/interim/kneeKL224")
    ap.add_argument("--manifests", default="data/processed/manifests")
    ap.add_argument("--run", default="outputs/runs/shipped_vgg19_wloss1")
    ap.add_argument("--suffix", default="", help="appended to the table and figure names")
    ap.add_argument("--splits", default="val,test")
    ap.add_argument("--claims", default="0.677,0.696,0.475", help="filename val_acc,test_acc,test_mse")
    ap.add_argument("--no-paper", action="store_true", help="omit the paper comparison (not the paper's model type)")
    ap.add_argument("--weights", default=None, help="state_dict to evaluate (default <run>/state_dict.pt)")
    ap.add_argument("--name", default="shipped_vgg19", help="stem for the table and figure names")
    args = ap.parse_args()
    RUN = args.run
    va, ta, tm = (float(v) for v in args.claims.split(","))
    FILENAME_CLAIMS = {"val": {"accuracy": va}, "test": {"accuracy": ta, "mse": tm}}
    PAPER = {} if args.no_paper else PAPER_VALUES

    seed_everything(0)
    device = torch.device("cpu")
    model = cls_model(SimpleNamespace(net_type="vgg", depth="19", pretrained=False, num_class=5))
    weights = args.weights or os.path.join(RUN, "state_dict.pt")
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    print(f"weights: {weights}")
    model.to(device).eval()
    loaders, sizes, n_class = data_load(SimpleNamespace(data_dir=args.data_dir, batch_size=16, seed=0))
    assert n_class == K

    table = []
    fig_cm = None
    for split in args.splits.split(","):
        manifest = {os.path.basename(r["filepath"]): r
                    for r in csv.DictReader(open(os.path.join(args.manifests, f"{split}.csv"), newline=""))}
        names, y, prob = predict(model, loaders[split], device)
        assert len(names) == sizes[split] == len(manifest)
        pred = prob.argmax(1)
        rows = []
        for name, t, pr, pv in zip(names, y, pred, prob):
            m = manifest[name]
            assert int(m["kl_grade"]) == t, f"label mismatch for {name}"
            rows.append(dict(image=m["filepath"], patient_id=m["patient_id"], laterality=m["laterality"],
                             true_kl=int(t), pred_kl=int(pr), **{f"p{k}": f"{pv[k]:.6f}" for k in range(K)}))
        with open(os.path.join(RUN, f"predictions_{split}.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)

        # recompute everything from the saved predictions
        saved = list(csv.DictReader(open(os.path.join(RUN, f"predictions_{split}.csv"), newline="")))
        yt = np.array([int(r["true_kl"]) for r in saved])
        yp = np.array([int(r["pred_kl"]) for r in saved])
        pats = np.array([r["patient_id"] for r in saved])

        acc_a, mse_a = confusion_metrics(yt.tolist(), yp.tolist())          # authors' path
        from sklearn.metrics import confusion_matrix as skcm
        c_auth = skcm(yt, yp)
        assert c_auth.shape == (K, K), "DC1: confusion matrix shrank"
        mae_a = ordinal_mse(c_auth, poly_num=1)
        c = cm_fixed(yt, yp)
        assert np.array_equal(c, c_auth)
        m = metrics_from_cm(c)
        assert np.isclose(m["accuracy"], acc_a) and np.isclose(m["mse"], mse_a) and np.isclose(m["mae"], mae_a)
        assert np.isclose(m["qwk"], cohen_kappa_score(yt, yp, labels=LABELS, weights="quadratic"))
        assert np.isclose(m["macro_f1"], f1_score(yt, yp, labels=LABELS, average="macro", zero_division=0))
        P, R, F, _ = precision_recall_fscore_support(yt, yp, labels=LABELS, zero_division=0)
        assert np.allclose([m[f"precision_kl{k}"] for k in LABELS], P) and np.allclose([m[f"recall_kl{k}"] for k in LABELS], R)
        assert np.allclose([m[f"f1_kl{k}"] for k in LABELS], F)
        ci = bootstrap(yt, yp, pats)

        for name, val in m.items():
            fc = FILENAME_CLAIMS.get(split, {}).get(name)
            pc = PAPER.get(split, {}).get(name)
            table.append(dict(split=split, metric=name, value=f"{val:.6f}", ci95_lower=f"{ci[name][0]:.6f}",
                              ci95_upper=f"{ci[name][1]:.6f}", value_3dp=f"{round(val, 3):.3f}",
                              filename_claim="" if fc is None else fc,
                              matches_filename_3dp="" if fc is None else round(val, 3) == fc,
                              paper_value="" if pc is None else pc,
                              paper_inside_ci="" if pc is None else ci[name][0] <= pc <= ci[name][1],
                              true_kl="", pred_kl="", n_images=len(yt), n_patients=len(np.unique(pats))))
        for i in LABELS:
            for j in LABELS:
                table.append(dict(split=split, metric="confusion_count", value=int(c[i, j]), ci95_lower="",
                                  ci95_upper="", value_3dp="", filename_claim="", matches_filename_3dp="",
                                  paper_value="", paper_inside_ci="", true_kl=i, pred_kl=j,
                                  n_images=len(yt), n_patients=len(np.unique(pats))))
        if split in ("test", "auto_test"):
            fig_cm, fig_m, fig_ci = c, m, ci

        print(f"\n== {split}: {len(yt)} images, {len(np.unique(pats))} patients")
        print("confusion matrix (rows true KL, cols predicted KL):")
        print("        " + "".join(f"{'P' + str(j):>7}" for j in LABELS))
        for i in LABELS:
            print(f"   T{i}   " + "".join(f"{c[i, j]:>7}" for j in LABELS))
        for name in ["accuracy", "mae", "mse", "qwk", "macro_f1"]:
            extra = []
            if name in FILENAME_CLAIMS.get(split, {}):
                extra.append(f"filename {FILENAME_CLAIMS[split][name]:.3f} "
                             f"({'match' if round(m[name], 3) == FILENAME_CLAIMS[split][name] else 'DIFFERS'} at 3 dp)")
            if name in PAPER.get(split, {}):
                pc = PAPER[split][name]
                extra.append(f"paper {pc:.3f} ({'inside' if ci[name][0] <= pc <= ci[name][1] else 'outside'} CI)")
            print(f"   {name:<9} {m[name]:.4f} [95% CI {ci[name][0]:.4f}, {ci[name][1]:.4f}]  " + "; ".join(extra))
        for k in LABELS:
            print(f"   KL{k}: precision {m[f'precision_kl{k}']:.3f}  recall {m[f'recall_kl{k}']:.3f}  f1 {m[f'f1_kl{k}']:.3f}")

    os.makedirs("outputs/tables", exist_ok=True)
    with open(f"outputs/tables/T1_{args.name}_eval{args.suffix}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0]))
        w.writeheader()
        w.writerows(table)

    os.makedirs("outputs/figures", exist_ok=True)
    draw_confusion_png(fig_cm, fig_m, fig_ci, f"outputs/figures/F1_{args.name}_confusion_matrix{args.suffix}.png",
                       title=f"Shipped VGG-19 {os.path.basename(RUN).split('_')[-1].replace('wloss', 'wloss=')} checkpoint")

    with open(os.path.join(RUN, "eval_env.json"), "w") as fh:   # never overwrite a training run's env.json
        json.dump(dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
                       numpy=np.__version__, sklearn=sklearn.__version__,
                       device=str(device), seed=0, bootstrap=dict(n=N_BOOT, seed=BOOT_SEED, unit="patient")), fh, indent=2)
    print(f"\nwrote outputs/tables/T1_{args.name}_eval{args.suffix}.csv, "
          f"outputs/figures/F1_{args.name}_confusion_matrix{args.suffix}.png, {RUN}/predictions_*.csv, {RUN}/eval_env.json")


if __name__ == "__main__":
    main()
