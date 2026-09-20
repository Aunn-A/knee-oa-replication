"""Compare our results against the values Chen et al. (2019) report, and emit T_comparison.csv.

The paper's values are held here as constants, each with the source it came from (evidence tier as defined in
REPLICATION_PLAN section 0 and used throughout DISCREPANCY_LOG). Our values are recomputed from the per-run
predictions so the table cannot drift from the runs.

Interval convention: `our_95CI` is across SEEDS — mean +/- t(0.975, n-1) * sd / sqrt(n) over the 3 runs of an arm.
That is the right interval for asking whether a published single number is consistent with our procedure, because it
carries training variance, which is the dominant component (F5). Patient-level bootstrap intervals for individual
runs are in the T1_* tables and are narrower; they answer a different question (test-set sampling for one model).

`paper_value_inside_our_CI` is left blank where the paper reports a direction rather than a number, or where we did
not attempt the quantity.

Output: outputs/tables/T_comparison.csv
Usage:  python -m src.report.compare_to_paper
"""

import csv
import os
import statistics as st

import numpy as np
from scipy import stats

ARMS = {"ordinal_wm04": "outputs/runs/e50a1c6e6461", "ordinal_wm02": "outputs/runs/61715240c972",
        "cross_entropy": "outputs/runs/7dd7e51fb5d2"}
SEEDS = [0, 1, 2]
OUT = "outputs/tables/T_comparison.csv"
FIELDS = ["metric", "paper_value", "our_mean", "our_sd", "our_95CI", "absolute_difference",
          "paper_value_inside_our_CI", "evidence_tier", "source_of_paper_value", "our_source", "note"]


def load(run, split="test"):
    rows = sorted(csv.DictReader(open(f"{run}/predictions_{split}.csv", newline="")), key=lambda r: r["image"])
    t = np.array([int(r["true_kl"]) for r in rows]); p = np.array([int(r["pred_kl"]) for r in rows])
    return t, p


def metrics(t, p):
    d = p - t; a = np.abs(d); err = a > 0
    k = 5
    c = np.bincount(t * k + p, minlength=k * k).reshape(k, k)
    w = np.abs(np.subtract.outer(np.arange(k), np.arange(k))) ** 2 / (k - 1) ** 2
    expct = np.outer(c.sum(1), c.sum(0)) / c.sum()
    tp = np.diag(c).astype(float)
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(c.sum(0) > 0, tp / c.sum(0), 0.0); rec = np.where(c.sum(1) > 0, tp / c.sum(1), 0.0)
        f1 = np.where(prec + rec > 0, 2 * prec * rec / (prec + rec), 0.0)
    return {"accuracy": float((a == 0).mean()), "mae": float(a.mean()), "mse": float((a ** 2).mean()),
            "qwk": float(1 - (w * c).sum() / (w * expct).sum()), "macro_f1": float(f1.mean()),
            "recall_kl1": float(rec[1]), "distant_error_share": float((a >= 2).sum() / err.sum()),
            "n_test": int(c.sum())}


def agg(arm, key, split="test"):
    v = [metrics(*load(f"{ARMS[arm]}/{s}", split))[key] for s in SEEDS]
    m, sd = st.mean(v), st.stdev(v)
    hw = stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v))
    return m, sd, (m - hw, m + hw), v


def row(metric, paper, arm=None, key=None, tier="", src="", note="", ours=None):
    if ours is None and arm:
        m, sd, ci, _ = agg(arm, key)
        ours = (m, sd, ci)
    if ours is None:
        return dict(metric=metric, paper_value=paper, our_mean="", our_sd="", our_95CI="", absolute_difference="",
                    paper_value_inside_our_CI="", evidence_tier=tier, source_of_paper_value=src,
                    our_source="not attempted", note=note)
    m, sd, ci = ours
    inside = "" if paper is None else (ci[0] <= paper <= ci[1])
    return dict(metric=metric, paper_value="" if paper is None else f"{paper:.4f}", our_mean=f"{m:.4f}",
                our_sd=f"{sd:.4f}", our_95CI=f"[{ci[0]:.4f}, {ci[1]:.4f}]",
                absolute_difference="" if paper is None else f"{m - paper:+.4f}",
                paper_value_inside_our_CI=inside, evidence_tier=tier, source_of_paper_value=src,
                our_source=f"3 seeds, {arm}" if arm else "", note=note)


def main():
    rows = []
    # headline grading results, compared against our wm04 arm: the configuration the paper describes
    rows.append(row("test_set_size", 1656.0, ours=(1656.0, 0.0, (1656.0, 1656.0)), tier="[3P]",
                    src="OsteoHRNet Table II; ClinNet; VL-OrdinalFormer",
                    note="verified exactly from the release; T0_split_audit.csv"))
    rows.append(row("accuracy_vgg19_ordinal", 0.697, "ordinal_wm04", "accuracy", "[ABS] [3P]",
                    "abstract; OsteoHRNet Table II 69.69%", "paper's configuration is wm04 (D2); F7 table"))
    rows.append(row("mae_vgg19_ordinal", 0.344, "ordinal_wm04", "mae", "[ABS] [3P]",
                    "abstract; OsteoHRNet Table II", "D4: 0.344 is not the shipped checkpoint's MAE either"))
    rows.append(row("qwk_vgg19_ordinal", 0.846, "ordinal_wm04", "qwk", "[3P]",
                    "OsteoHRNet Table II (computed by them, not by Chen et al.)"))
    for key, label in [("mse", "mse_vgg19_ordinal"), ("macro_f1", "macro_f1_vgg19_ordinal"),
                       ("recall_kl1", "recall_kl1_vgg19_ordinal"), ("distant_error_share", "distant_error_share_ordinal")]:
        rows.append(row(label, None, "ordinal_wm04", key, "[GAP]", "not reported by the paper",
                        "F3 for KL1 recall; F7 for the distant-error share"))
    # cross-entropy arm, for the paper's central claim
    for key, label in [("accuracy", "accuracy_vgg19_cross_entropy"), ("mse", "mse_vgg19_cross_entropy"),
                       ("distant_error_share", "distant_error_share_cross_entropy")]:
        rows.append(row(label, None, "cross_entropy", key, "[GAP]",
                        "paper reports the ordinal-vs-CE direction only, no values (R7)", "F7"))
    # the claim itself, as a difference
    for key, label, direction in [("accuracy", "ordinal_minus_ce_accuracy", "paper claims ordinal higher"),
                                  ("mse", "ordinal_minus_ce_mse", "paper implies ordinal lower"),
                                  ("distant_error_share", "ordinal_minus_ce_distant_share", "not reported")]:
        a = [metrics(*load(f"{ARMS['ordinal_wm04']}/{s}"))[key] for s in SEEDS]
        b = [metrics(*load(f"{ARMS['cross_entropy']}/{s}"))[key] for s in SEEDS]
        d = [x - y for x, y in zip(a, b)]
        m, sd = st.mean(d), st.stdev(d)
        hw = stats.t.ppf(0.975, 2) * sd / np.sqrt(3)
        r = row(label, None, ours=(m, sd, (m - hw, m + hw)), tier="[GAP]", src=direction,
                note=f"paired across matched seeds; p={stats.ttest_rel(a, b).pvalue:.3f}")
        r["our_source"] = "3 matched seeds, wm04 vs cross-entropy"
        rows.append(r)
    # auto_test (Target E) and the stage we skipped
    auto_run = f"{ARMS['ordinal_wm04']}/0"   # Target E scored the best-by-validation checkpoint of each arm, not all seeds
    if os.path.exists(f"{auto_run}/predictions_auto_test.csv"):
        a_auto = metrics(*load(auto_run, "auto_test"))["accuracy"]
        a_test = metrics(*load(auto_run, "test"))["accuracy"]
        r = row("accuracy_auto_test", None, ours=(a_auto, float("nan"), (float("nan"), float("nan"))), tier="[GAP]",
                src="paper reports no auto_test grading result (R10)",
                note=f"single run (wm04 seed 0), 1,526 knees (D12); same model on the manual fold {a_test:.4f}; "
                     f"F6: matched on the same knees the crops cost nothing, the fold is an easier subset")
        r["our_sd"] = ""; r["our_95CI"] = "see T1_targetE_auto_vs_manual.csv"; r["our_source"] = "1 run, ordinal_wm04 seed 0"
        rows.append(r)
    for label, paper, tier, src, note in [
            ("detection_mean_jaccard", 0.858, "[ABS]", "abstract", "Stage 1 not attempted (REPLICATION_PLAN section 2)"),
            ("detection_recall_at_ji_0.75", 0.922, "[ABS]", "abstract", "not attempted; D13 gives corroborating [INF] only"),
            ("architecture_comparison_target_D", None, "[ABS]", "abstract states VGG-19 best", "dropped, ANALYSIS_PLAN amendment 2"),
            ("weight_matrix_comparison_wm01_wm03", None, "[CODE]", "test_kl.sh credits wm04", "dropped, ANALYSIS_PLAN amendment 2; wm02 vs wm04 in F4"),
            ("external_validation_MOST", None, "[CODE]", "loader has MOST hooks", "no MOST data in the release (D9)")]:
        rows.append(row(label, paper, tier=tier, src=src, note=note))

    os.makedirs("outputs/tables", exist_ok=True)
    with open(OUT, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)

    print(f"{'metric':<36}{'paper':>8}{'ours':>9}{'sd':>8}{'95% CI (seeds)':>22}{'diff':>9}{'inside':>8}")
    for r in rows:
        if r["our_mean"]:
            print(f"{r['metric']:<36}{r['paper_value'] or '-':>8}{r['our_mean']:>9}{r['our_sd']:>8}"
                  f"{r['our_95CI']:>22}{r['absolute_difference'] or '-':>9}{str(r['paper_value_inside_our_CI']):>8}")
        else:
            print(f"{r['metric']:<36}{r['paper_value'] or '-':>8}{'not attempted':>9}")
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    main()
