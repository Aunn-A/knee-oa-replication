"""Directional bias and per-class recall for the authors' shipped VGG-19 wloss=1 and wloss=0 checkpoints.

Inputs:  outputs/runs/shipped_vgg19_wloss{1,0}/predictions_test.csv (src/eval/eval_shipped.py)
Outputs: outputs/tables/T2_directional_bias.csv
         outputs/tables/T2_per_class_recall.csv

Directional bias: over-calls (pred > true) vs under-calls (pred < true); the under:over ratio; the mean signed
error; and an exact two-sided binomial test of symmetry within each model (H0: an error is equally likely to be
an over-call or an under-call, i.e. p = 0.5 among directional errors). Proportions carry exact Clopper-Pearson
intervals; the ratio and the between-model differences carry percentile bootstrap intervals over patients
(both knees move together), 2,000 resamples, seed 1234, the same patients drawn for both models so differences are paired.

Per-class recall: recall for each KL grade in both models, with exact Clopper-Pearson intervals and the paired
bootstrap difference.

Both models are single shipped checkpoints, so intervals cover patient sampling only, not training variance.

Usage: python -m src.eval.error_structure
"""

import csv
import os

import numpy as np
from scipy.stats import binomtest

RUNS = {"wloss1": "outputs/runs/shipped_vgg19_wloss1/predictions_test.csv",
        "wloss0": "outputs/runs/shipped_vgg19_wloss0/predictions_test.csv"}
DIR_OUT, REC_OUT = "outputs/tables/T2_directional_bias.csv", "outputs/tables/T2_per_class_recall.csv"
N_BOOT, SEED, GRADES = 2000, 1234, [0, 1, 2, 3, 4]


def load():
    data = {}
    for k, path in RUNS.items():
        rows = sorted(csv.DictReader(open(path, newline="")), key=lambda r: r["image"])
        data[k] = (np.array([int(r["true_kl"]) for r in rows]), np.array([int(r["pred_kl"]) for r in rows]),
                   np.array([r["patient_id"] for r in rows]), [r["image"] for r in rows])
    (t1, _, p1, i1), (t0, _, p0, i0) = data["wloss1"], data["wloss0"]
    if i1 != i0 or not np.array_equal(t1, t0) or not np.array_equal(p1, p0):
        raise AssertionError("prediction files differ in images, labels or patients")
    return data


def direction_stats(t, p):
    d = p - t
    over, under = int((d > 0).sum()), int((d < 0).sum())
    dirn = over + under
    return {"n_errors": dirn, "n_over": over, "n_under": under,
            "under_frac_of_errors": under / dirn if dirn else np.nan,
            "ratio_under_over": under / over if over else np.inf,
            "mean_signed_error": float(d.mean())}


def recall_stats(t, p):
    return {f"recall_kl{g}": float((p[t == g] == g).mean()) for g in GRADES}


def boot(data, fn):
    t, pats = data["wloss1"][0], data["wloss1"][2]
    uniq = np.unique(pats)
    idx_of = {u: np.flatnonzero(pats == u) for u in uniq}
    rng = np.random.default_rng(SEED)
    out = {"wloss1": [], "wloss0": [], "diff": []}
    for _ in range(N_BOOT):
        idx = np.concatenate([idx_of[u] for u in rng.choice(uniq, size=len(uniq), replace=True)])
        a, b = fn(t[idx], data["wloss1"][1][idx]), fn(t[idx], data["wloss0"][1][idx])
        out["wloss1"].append(a)
        out["wloss0"].append(b)
        out["diff"].append({k: a[k] - b[k] for k in a})
    return out


def ci(boots, arm, key):
    v = np.array([x[key] for x in boots[arm]], dtype=float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main():
    data = load()
    n = len(data["wloss1"][0])
    obs = {a: direction_stats(data[a][0], data[a][1]) for a in ["wloss1", "wloss0"]}
    rec = {a: recall_stats(data[a][0], data[a][1]) for a in ["wloss1", "wloss0"]}
    bd, br = boot(data, direction_stats), boot(data, recall_stats)

    rows = []
    for arm in ["wloss1", "wloss0", "diff"]:
        name = {"wloss1": "vgg19_wloss1", "wloss0": "vgg19_wloss0", "diff": "wloss1_minus_wloss0"}[arm]
        for k in obs["wloss1"]:
            val = obs["wloss1"][k] - obs["wloss0"][k] if arm == "diff" else obs[arm][k]
            lo, hi = ci(bd, arm, k)
            r = dict(model=name, metric=k, value=f"{val:.6f}", ci95_lower=f"{lo:.6f}", ci95_upper=f"{hi:.6f}",
                     ci_method="patient bootstrap, paired" if arm == "diff" else "patient bootstrap",
                     exact_binomial_p="", ci_excludes_zero="" if arm != "diff" else not (lo <= 0 <= hi), n_images=n)
            if arm != "diff" and k == "under_frac_of_errors":
                bt = binomtest(obs[arm]["n_under"], obs[arm]["n_errors"], 0.5)
                lo_e, hi_e = bt.proportion_ci(0.95, method="exact")
                r.update(exact_binomial_p=f"{bt.pvalue:.3g}", ci_method="Clopper-Pearson exact",
                         ci95_lower=f"{lo_e:.6f}", ci95_upper=f"{hi_e:.6f}")
            rows.append(r)
    os.makedirs("outputs/tables", exist_ok=True)
    with open(DIR_OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    rrows = []
    for arm in ["wloss1", "wloss0", "diff"]:
        name = {"wloss1": "vgg19_wloss1", "wloss0": "vgg19_wloss0", "diff": "wloss1_minus_wloss0"}[arm]
        for g in GRADES:
            k = f"recall_kl{g}"
            support = int((data["wloss1"][0] == g).sum())
            val = rec["wloss1"][k] - rec["wloss0"][k] if arm == "diff" else rec[arm][k]
            lo, hi = ci(br, arm, k)
            method = "patient bootstrap, paired" if arm == "diff" else "Clopper-Pearson exact"
            if arm != "diff":
                bt = binomtest(int(round(rec[arm][k] * support)), support, 0.5)
                lo, hi = bt.proportion_ci(0.95, method="exact")
            rrows.append(dict(model=name, kl_grade=g, support=support, recall=f"{val:.6f}",
                              ci95_lower=f"{lo:.6f}", ci95_upper=f"{hi:.6f}", ci_method=method,
                              ci_excludes_zero="" if arm != "diff" else not (lo <= 0 <= hi)))
    with open(REC_OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rrows[0])); w.writeheader(); w.writerows(rrows)

    print(f"{'':<26}{'wloss=1 (ordinal)':>26}{'wloss=0 (cross-entropy)':>28}{'difference (paired)':>28}")
    for k in ["n_errors", "n_over", "n_under", "ratio_under_over", "under_frac_of_errors", "mean_signed_error"]:
        cells = []
        for arm in ["wloss1", "wloss0", "diff"]:
            val = obs["wloss1"][k] - obs["wloss0"][k] if arm == "diff" else obs[arm][k]
            lo, hi = ci(bd, arm, k)
            f = "{:+.0f}" if arm == "diff" and k.startswith("n_") else "{:.0f}" if k.startswith("n_") else \
                "{:+.3f}" if arm == "diff" else "{:.3f}"
            cells.append(f"{f.format(val)} [{f.format(lo)}, {f.format(hi)}]")
        print(f"{k:<26}{cells[0]:>26}{cells[1]:>28}{cells[2]:>28}")
    for arm in ["wloss1", "wloss0"]:
        bt = binomtest(obs[arm]["n_under"], obs[arm]["n_errors"], 0.5)
        print(f"exact binomial, symmetry of {arm}: under {obs[arm]['n_under']} of {obs[arm]['n_errors']} directional errors, "
              f"p = {bt.pvalue:.3g}, under-fraction 95% CI {bt.proportion_ci(0.95, method='exact').low:.3f}-"
              f"{bt.proportion_ci(0.95, method='exact').high:.3f}")

    print(f"\n{'KL':<5}{'support':>9}{'recall wloss=1':>28}{'recall wloss=0':>28}{'difference':>26}")
    for g in GRADES:
        k = f"recall_kl{g}"
        support = int((data["wloss1"][0] == g).sum())
        cells = []
        for arm in ["wloss1", "wloss0"]:
            bt = binomtest(int(round(rec[arm][k] * support)), support, 0.5)
            c = bt.proportion_ci(0.95, method="exact")
            cells.append(f"{rec[arm][k]:.3f} [{c.low:.3f}, {c.high:.3f}]")
        lo, hi = ci(br, "diff", k)
        cells.append(f"{rec['wloss1'][k] - rec['wloss0'][k]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print(f"{g:<5}{support:>9}{cells[0]:>28}{cells[1]:>28}{cells[2]:>26}")
    print(f"\nwrote {DIR_OUT} and {REC_OUT}")


if __name__ == "__main__":
    main()
