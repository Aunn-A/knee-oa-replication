"""Target E: what automating joint localisation actually costs, separating crop quality from subset selection.

auto_test holds 1,526 of the 1,656 test knees: the ones the authors' detector localised (D12, D13). Comparing the two
folds directly confounds two things: (a) the detector's crops differ from the manual ones, and (b) auto_test is a
subset, and the knees the detector missed may not be typical. This script separates them.

  matched   the 1,430 knees present in BOTH folds with a known side (the 715 patients with both crops, D12) —
            same knees, different crops, so this isolates the crop effect. Paired patient bootstrap, 2,000 resamples.
  missing   manual-fold accuracy on knees absent from auto_test versus the knees present, which tests whether the
            detector's misses were harder cases. The 17 patients with no crop contribute 34 identifiable knees; for
            the 96 patients with one crop the missing side is unknown (D12), so those patients are reported as a
            whole-patient group rather than per knee.

Inputs:  outputs/runs/<run>/predictions_test.csv and predictions_auto_test.csv
Output:  outputs/tables/T1_targetE_auto_vs_manual.csv

Usage: python -m src.eval.auto_test_gap
"""

import csv
import os

import numpy as np

RUNS = {"shipped_wloss1": "outputs/runs/shipped_vgg19_wloss1",
        "shipped_wloss0": "outputs/runs/shipped_vgg19_wloss0",
        "ours_wm04_seed0": "outputs/runs/e50a1c6e6461/0",
        "ours_wm02_seed1": "outputs/runs/61715240c972/1"}
OUT = "outputs/tables/T1_targetE_auto_vs_manual.csv"
N_BOOT, SEED = 2000, 1234


def load(path):
    rows = list(csv.DictReader(open(path, newline="")))
    return {(r["patient_id"], r["laterality"]): (int(r["true_kl"]), int(r["pred_kl"])) for r in rows}, rows


def acc(pairs):
    return float(np.mean([t == p for t, p in pairs])) if pairs else float("nan")


def boot_paired(keys, man, auto, seed=SEED):
    pats = sorted({k[0] for k in keys})
    by_pat = {p: [k for k in keys if k[0] == p] for p in pats}
    rng = np.random.default_rng(seed)
    d = []
    for _ in range(N_BOOT):
        pick = rng.choice(pats, len(pats), replace=True)
        ks = [k for p in pick for k in by_pat[p]]
        d.append(acc([auto[k] for k in ks]) - acc([man[k] for k in ks]))
    return np.percentile(d, 2.5), np.percentile(d, 97.5)


def main():
    rows_out = []
    print(f"{'run':<17}{'manual all':>12}{'auto all':>10}{'manual matched':>16}{'auto matched':>14}{'paired diff (matched)':>26}")
    for name, run in RUNS.items():
        man, man_rows = load(os.path.join(run, "predictions_test.csv"))
        auto, auto_rows = load(os.path.join(run, "predictions_auto_test.csv"))
        matched = sorted(k for k in auto if k[1] != "unknown" and k in man)
        unknown_pats = sorted({r["patient_id"] for r in auto_rows if r["laterality"] == "unknown"})
        auto_pats = {k[0] for k in auto}
        absent_pats = sorted({k[0] for k in man} - auto_pats)

        a_all, m_all = acc(list(auto.values())), acc(list(man.values()))
        a_m = acc([auto[k] for k in matched]); m_m = acc([man[k] for k in matched])
        lo, hi = boot_paired(matched, man, auto)
        # manual-fold accuracy by detector outcome
        m_absent = acc([man[k] for k in man if k[0] in absent_pats])
        m_partial = acc([man[k] for k in man if k[0] in unknown_pats])
        m_present = acc([man[k] for k in matched])
        print(f"{name:<17}{m_all:>12.4f}{a_all:>10.4f}{m_m:>16.4f}{a_m:>14.4f}"
              f"{a_m - m_m:>+14.4f} [{lo:+.4f}, {hi:+.4f}]")
        for metric, value, extra in [
                ("manual_all_1656", m_all, ""), ("auto_all_1526", a_all, ""),
                ("naive_difference", a_all - m_all, "confounded: different knees"),
                ("manual_matched_1430", m_m, ""), ("auto_matched_1430", a_m, ""),
                ("matched_difference", a_m - m_m, f"paired 95% CI [{lo:.4f}, {hi:.4f}]"),
                ("manual_acc_knees_both_crops_found", m_present, "715 patients, 1430 knees"),
                ("manual_acc_patients_one_crop_found", m_partial, f"{len(unknown_pats)} patients, both knees"),
                ("manual_acc_patients_no_crop_found", m_absent, f"{len(absent_pats)} patients, {len(absent_pats)*2} knees")]:
            rows_out.append(dict(run=name, metric=metric, value=f"{value:.6f}", detail=extra))
    os.makedirs("outputs/tables", exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["run", "metric", "value", "detail"])
        w.writeheader(); w.writerows(rows_out)

    print(f"\nmanual-fold accuracy by what the detector found (same model, same manual crops):")
    print(f"{'run':<17}{'both crops (1430)':>19}{'one crop (192)':>16}{'no crop (34)':>14}")
    for name in RUNS:
        r = {x["metric"]: float(x["value"]) for x in rows_out if x["run"] == name}
        print(f"{name:<17}{r['manual_acc_knees_both_crops_found']:>19.4f}"
              f"{r['manual_acc_patients_one_crop_found']:>16.4f}{r['manual_acc_patients_no_crop_found']:>14.4f}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
