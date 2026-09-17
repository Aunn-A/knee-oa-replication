"""Adjacent (|d|=1) vs distant (|d|>=2) errors for the authors' shipped VGG-19 wloss=1 and wloss=0 checkpoints.

Inputs:  outputs/runs/shipped_vgg19_wloss{1,0}/predictions_test.csv (src/eval/eval_shipped.py)
Output:  outputs/tables/T1_shipped_error_split.csv

For each model, from the observed fixed 5x5 test confusion matrix: number of errors, adjacent and distant
counts, each as a fraction of errors and of all images, and the error-size distribution. The paired difference
(wloss=1 minus wloss=0) uses the same 1,656 images. 95% CIs: percentile bootstrap over patients (both knees move
together), 2,000 resamples, seed 1234; each resample draws the same patients for both models, so differences are paired.
Single shipped checkpoint per arm: CIs cover sampling of patients, not training/seed variance.

Usage: python -m src.eval.error_split
"""

import csv
import os

import numpy as np

from sklearn.metrics import confusion_matrix

RUNS = {"wloss1": "outputs/runs/shipped_vgg19_wloss1/predictions_test.csv",
        "wloss0": "outputs/runs/shipped_vgg19_wloss0/predictions_test.csv"}
OUT = "outputs/tables/T1_shipped_error_split.csv"
N_BOOT, SEED = 2000, 1234


def load(path):
    rows = sorted(csv.DictReader(open(path, newline="")), key=lambda r: r["image"])
    return ([r["image"] for r in rows], np.array([int(r["true_kl"]) for r in rows]),
            np.array([int(r["pred_kl"]) for r in rows]), np.array([r["patient_id"] for r in rows]))


def split_stats(t, p):
    d = np.abs(t - p)
    n, err = len(d), int((d > 0).sum())
    adj, dist = int((d == 1).sum()), int((d >= 2).sum())
    return {"n_images": n, "n_errors": err, "n_adjacent": adj, "n_distant": dist,
            "n_d2": int((d == 2).sum()), "n_d3": int((d == 3).sum()), "n_d4": int((d == 4).sum()),
            "accuracy": 1 - err / n, "adjacent_frac_of_errors": adj / err, "distant_frac_of_errors": dist / err,
            "adjacent_frac_of_images": adj / n, "distant_frac_of_images": dist / n,
            "mae": d.mean(), "mse": (d ** 2).mean()}


def main():
    data = {k: load(v) for k, v in RUNS.items()}
    imgs1, t1, _, pats = data["wloss1"]
    imgs0, t0, _, pats0 = data["wloss0"]
    if imgs1 != imgs0 or not np.array_equal(t1, t0) or not np.array_equal(pats, pats0):
        raise AssertionError("the two prediction files do not cover the same images and labels")

    obs = {k: split_stats(v[1], v[2]) for k, v in data.items()}
    uniq = np.unique(pats)
    idx_of = {u: np.flatnonzero(pats == u) for u in uniq}
    rng = np.random.default_rng(SEED)
    boots = {"wloss1": [], "wloss0": [], "diff": []}
    for _ in range(N_BOOT):
        idx = np.concatenate([idx_of[u] for u in rng.choice(uniq, size=len(uniq), replace=True)])
        a = split_stats(t1[idx], data["wloss1"][2][idx])
        b = split_stats(t1[idx], data["wloss0"][2][idx])
        boots["wloss1"].append(a)
        boots["wloss0"].append(b)
        boots["diff"].append({k: a[k] - b[k] for k in a})

    def ci(arm, key):
        v = [x[key] for x in boots[arm]]
        return np.percentile(v, 2.5), np.percentile(v, 97.5)

    metrics = [k for k in obs["wloss1"] if k != "n_images"]
    rows = []
    for arm in ["wloss1", "wloss0", "diff"]:
        for k in metrics:
            val = obs["wloss1"][k] - obs["wloss0"][k] if arm == "diff" else obs[arm][k]
            lo, hi = ci(arm, k)
            rows.append(dict(model={"wloss1": "vgg19_wloss1", "wloss0": "vgg19_wloss0",
                                    "diff": "wloss1_minus_wloss0"}[arm],
                             metric=k, value=f"{val:.6f}", ci95_lower=f"{lo:.6f}", ci95_upper=f"{hi:.6f}",
                             ci_excludes_zero="" if arm != "diff" else not (lo <= 0 <= hi),
                             n_images=len(t1), n_patients=len(uniq)))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    for arm in ["wloss1", "wloss0"]:
        c = confusion_matrix(t1, data[arm][2], labels=[0, 1, 2, 3, 4])
        print(f"\nVGG-19 {arm} test confusion matrix (rows true, cols predicted):")
        for i in range(5):
            print("   " + " ".join(f"{c[i, j]:>5}" for j in range(5)))
    print(f"\n{'metric':<26}{'wloss=1':>24}{'wloss=0':>24}{'difference (paired)':>30}")
    for k in ["accuracy", "n_errors", "n_adjacent", "n_distant", "n_d2", "n_d3", "n_d4",
              "adjacent_frac_of_errors", "distant_frac_of_errors", "distant_frac_of_images", "mae", "mse"]:
        cells = []
        for arm in ["wloss1", "wloss0", "diff"]:
            val = obs["wloss1"][k] - obs["wloss0"][k] if arm == "diff" else obs[arm][k]
            lo, hi = ci(arm, k)
            fmt = "{:+.0f}" if arm == "diff" and k.startswith("n_") else "{:.0f}" if k.startswith("n_") else \
                  "{:+.4f}" if arm == "diff" else "{:.4f}"
            cells.append(f"{fmt.format(val)} [{fmt.format(lo)}, {fmt.format(hi)}]")
        print(f"{k:<26}{cells[0]:>24}{cells[1]:>24}{cells[2]:>30}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
