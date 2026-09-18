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
       python -m src.eval.error_structure --runs wm04=outputs/runs/<hash>/0 wm02=outputs/runs/<hash>/0 \
           --dir_out outputs/tables/T2_targetC_directional.csv --rec_out outputs/tables/T2_targetC_recall.csv
The first --runs entry is arm A, the second arm B; differences are A minus B.
"""

import argparse
import csv
import os

import numpy as np
from scipy.stats import binomtest

RUNS = {"vgg19_wloss1": "outputs/runs/shipped_vgg19_wloss1/predictions_test.csv",
        "vgg19_wloss0": "outputs/runs/shipped_vgg19_wloss0/predictions_test.csv"}
ARM_A, ARM_B = "vgg19_wloss1", "vgg19_wloss0"
DIR_OUT, REC_OUT = "outputs/tables/T2_directional_bias.csv", "outputs/tables/T2_per_class_recall.csv"
N_BOOT, SEED, GRADES = 2000, 1234, [0, 1, 2, 3, 4]


def load():
    data = {}
    for k, path in RUNS.items():
        rows = sorted(csv.DictReader(open(path, newline="")), key=lambda r: r["image"])
        data[k] = (np.array([int(r["true_kl"]) for r in rows]), np.array([int(r["pred_kl"]) for r in rows]),
                   np.array([r["patient_id"] for r in rows]), [r["image"] for r in rows])
    (t1, _, p1, i1), (t0, _, p0, i0) = data[ARM_A], data[ARM_B]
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
    t, pats = data[ARM_A][0], data[ARM_A][2]
    uniq = np.unique(pats)
    idx_of = {u: np.flatnonzero(pats == u) for u in uniq}
    rng = np.random.default_rng(SEED)
    out = {ARM_A: [], ARM_B: [], "diff": []}
    for _ in range(N_BOOT):
        idx = np.concatenate([idx_of[u] for u in rng.choice(uniq, size=len(uniq), replace=True)])
        a, b = fn(t[idx], data[ARM_A][1][idx]), fn(t[idx], data[ARM_B][1][idx])
        out[ARM_A].append(a)
        out[ARM_B].append(b)
        out["diff"].append({k: a[k] - b[k] for k in a})
    return out


def ci(boots, arm, key):
    v = np.array([x[key] for x in boots[arm]], dtype=float)
    v = v[np.isfinite(v)]
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def main():
    global RUNS, ARM_A, ARM_B, DIR_OUT, REC_OUT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", nargs=2, default=None, metavar="NAME=RUN_DIR",
                    help="two arms as name=run_dir (predictions_test.csv inside); differences are first minus second")
    ap.add_argument("--dir_out", default=DIR_OUT)
    ap.add_argument("--rec_out", default=REC_OUT)
    args = ap.parse_args()
    if args.runs:
        pairs = [x.split("=", 1) for x in args.runs]
        RUNS = {k: os.path.join(v, "predictions_test.csv") for k, v in pairs}
        ARM_A, ARM_B = pairs[0][0], pairs[1][0]
    DIR_OUT, REC_OUT = args.dir_out, args.rec_out
    data = load()
    n = len(data[ARM_A][0])
    obs = {a: direction_stats(data[a][0], data[a][1]) for a in [ARM_A, ARM_B]}
    rec = {a: recall_stats(data[a][0], data[a][1]) for a in [ARM_A, ARM_B]}
    bd, br = boot(data, direction_stats), boot(data, recall_stats)

    rows = []
    labels = {ARM_A: ARM_A, ARM_B: ARM_B, "diff": f"{ARM_A}_minus_{ARM_B}"}
    for arm in [ARM_A, ARM_B, "diff"]:
        name = labels[arm]
        for k in obs[ARM_A]:
            val = obs[ARM_A][k] - obs[ARM_B][k] if arm == "diff" else obs[arm][k]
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
    for arm in [ARM_A, ARM_B, "diff"]:
        name = labels[arm]
        for g in GRADES:
            k = f"recall_kl{g}"
            support = int((data[ARM_A][0] == g).sum())
            val = rec[ARM_A][k] - rec[ARM_B][k] if arm == "diff" else rec[arm][k]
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

    print(f"{'':<26}{ARM_A:>26}{ARM_B:>28}{'difference (paired)':>28}")
    for k in ["n_errors", "n_over", "n_under", "ratio_under_over", "under_frac_of_errors", "mean_signed_error"]:
        cells = []
        for arm in [ARM_A, ARM_B, "diff"]:
            val = obs[ARM_A][k] - obs[ARM_B][k] if arm == "diff" else obs[arm][k]
            lo, hi = ci(bd, arm, k)
            f = "{:+.0f}" if arm == "diff" and k.startswith("n_") else "{:.0f}" if k.startswith("n_") else \
                "{:+.3f}" if arm == "diff" else "{:.3f}"
            cells.append(f"{f.format(val)} [{f.format(lo)}, {f.format(hi)}]")
        print(f"{k:<26}{cells[0]:>26}{cells[1]:>28}{cells[2]:>28}")
    for arm in [ARM_A, ARM_B]:
        bt = binomtest(obs[arm]["n_under"], obs[arm]["n_errors"], 0.5)
        print(f"exact binomial, symmetry of {arm}: under {obs[arm]['n_under']} of {obs[arm]['n_errors']} directional errors, "
              f"p = {bt.pvalue:.3g}, under-fraction 95% CI {bt.proportion_ci(0.95, method='exact').low:.3f}-"
              f"{bt.proportion_ci(0.95, method='exact').high:.3f}")

    print(f"\n{'KL':<5}{'support':>9}{('recall ' + ARM_A):>28}{('recall ' + ARM_B):>28}{'difference':>26}")
    for g in GRADES:
        k = f"recall_kl{g}"
        support = int((data[ARM_A][0] == g).sum())
        cells = []
        for arm in [ARM_A, ARM_B]:
            bt = binomtest(int(round(rec[arm][k] * support)), support, 0.5)
            c = bt.proportion_ci(0.95, method="exact")
            cells.append(f"{rec[arm][k]:.3f} [{c.low:.3f}, {c.high:.3f}]")
        lo, hi = ci(br, "diff", k)
        cells.append(f"{rec[ARM_A][k] - rec[ARM_B][k]:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print(f"{g:<5}{support:>9}{cells[0]:>28}{cells[1]:>28}{cells[2]:>26}")
    print(f"\nwrote {DIR_OUT} and {REC_OUT}")


if __name__ == "__main__":
    main()
