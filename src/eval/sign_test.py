"""Exact two-sided binomial sign test on the authors' shipped checkpoints: wloss=1 vs wloss=0.

Input:  outputs/tables/T0_shipped_checkpoints.csv (from src/data/audit_checkpoints.py)
Output: outputs/tables/T1_shipped_signtest.csv

For each of the 13 architectures (net_type-depth) the paired difference is
(wloss=1 value) - (wloss=0 value), taken separately for test_accuracy and test_mse.
Zero differences are dropped before testing, as is standard for the sign test.
The p-value is exact: 2 * P(X >= max(n_pos, n_neg)) for X ~ Binomial(n_nonzero, 0.5), capped at 1.
A distribution-free confidence interval for the median difference is taken from order
statistics (the largest symmetric interval whose binomial coverage is at least 95%).

Limitations, stated plainly:
- These are the AUTHORS' single runs, one checkpoint per architecture and loss, with no
  seed replication. Run-to-run variance is unknown (the original train_kl.py sets no seed),
  so a consistent sign across architectures cannot be separated from seed noise within any one.
- Values come from checkpoint filenames rounded to 3 dp, so each value is precise to about
  +/-0.0005 and each paired difference to about +/-0.001. Differences with |d| <= 0.001 have
  an unreliable sign; they are counted in n_abs_diff_le_rounding.
- All 13 architectures were trained and tested on one dataset and one split (the same 1,656
  test images), so the 13 pairs are not fully independent observations. The nominal p-value
  assumes independence and overstates the evidence.
- The weight matrix used for the wloss=1 runs is not recorded in the names (DISCREPANCY_LOG D11).
- The test set picked no checkpoint (selection used validation accuracy), but it was scored
  repeatedly during training (DISCREPANCY_LOG D7).

Interpretation. The first two points are [INF] from filenames across 13 architectures; the rest are OBSERVED for VGG-19.
- Relative to the wloss=0 baseline, the MSE effect is much larger than the accuracy effect.
  Median MSE difference -0.043 on a wloss=0 median of 0.562 is about -7.5% (median of the
  per-architecture relative differences: -7.3%). Median accuracy difference +0.009 on a wloss=0
  median of 0.668 is about +1.35% (per-architecture median +1.4%). Proportionally, MSE moves
  roughly 5-6 times as much as accuracy.
- This is the pattern expected of an ordinal loss. Squared error is dominated by distant errors
  (a 2-grade miss costs 4, a 3-grade miss 9), so a loss that penalises distance should pull errors
  toward the diagonal without turning many wrong answers into right ones. Accuracy cannot see that
  difference: a 3-grade miss and a 1-grade miss both count as simply wrong.
- OBSERVED (VGG-19). That mechanism was an inference from filenames alone. For VGG-19 it is now observable: both shipped VGG-19
  checkpoints were evaluated on the 1,656 test images (outputs/tables/T1_shipped_error_split.csv,
  src/eval/error_split.py). Observed confusion matrices, errors by size:
      wloss=1: 503 errors = 412 adjacent (|d|=1) + 91 distant (89 at |d|=2, 2 at |d|=3)
      wloss=0: 509 errors = 406 adjacent + 103 distant (102 at |d|=2, 1 at |d|=3)
  The direction matches the mechanism. With the ordinal loss there are 12 fewer distant errors but only 6 fewer
  errors overall, so the distant share of errors falls from 20.2% to 18.1% and the adjacent share rises from 79.8% to
  81.9%. The change is mainly among |d|=2 errors, which drive squared error: MSE -0.022 vs accuracy +0.004.
- For this one pair the effect is not statistically distinguishable from zero. Paired patient-bootstrap 95% CIs
  (wloss=1 minus wloss=0): distant errors -12 [-30, +6]; distant share of errors -0.021 [-0.056, +0.011];
  MSE -0.022 [-0.066, +0.024]; accuracy +0.004 [-0.018, +0.026]. These CIs cover patient sampling only, not
  run-to-run variance.
- The matrices also show where errors moved, not only their size. wloss=1 predicts KL2 for true KL1 more often
  (108 vs 72) and KL0 less often (131 vs 158); KL4 recall rises (43/51 vs 39/51) and KL0 recall falls (556 vs 578 of
  639). Compression toward the diagonal is not uniform across grades.
- VGG-19 is 1 of the 13 architecture pairs, and the weight matrix behind wloss=1 is still unknown (D11). The other
  12 pairs remain filename-only, so for them the mechanism is still inferred, not observed.

Usage: python -m src.eval.sign_test
"""

import argparse
import csv
import os
from math import comb
from statistics import median

METRICS = ["test_accuracy", "test_mse"]
ROUNDING = 0.001
CI_LEVEL = 0.95
FIELDS = ["metric", "n_pairs", "n_nonzero", "n_positive", "n_negative", "n_zero",
          "p_value_exact_two_sided", "median_difference", "min_difference", "max_difference",
          "median_ci_lower", "median_ci_upper", "median_ci_coverage", "n_abs_diff_le_rounding",
          "direction", "source"]


def binom_cdf(k, n):
    """P(X <= k) for X ~ Binomial(n, 0.5)."""
    return sum(comb(n, i) for i in range(0, k + 1)) / 2 ** n


def sign_test_p(n_pos, n_neg):
    n = n_pos + n_neg
    if n == 0:
        return 1.0
    k = max(n_pos, n_neg)
    return min(1.0, 2 * (1 - binom_cdf(k - 1, n)))


def median_ci(diffs, level=CI_LEVEL):
    """Order-statistic CI [x_(r), x_(n+1-r)] with coverage 1 - 2*P(X <= r-1) >= level."""
    x = sorted(diffs)
    n = len(x)
    best = None
    for r in range(1, n // 2 + 1):
        coverage = 1 - 2 * binom_cdf(r - 1, n)
        if coverage >= level:
            best = (x[r - 1], x[n - r], coverage)
    return best if best else (x[0], x[-1], 1 - 2 * binom_cdf(0, n))


def paired_differences(rows, metric):
    by_model = {}
    for r in rows:
        if not r["model"]:
            continue
        by_model.setdefault(r["model"], {})
        w = int(r["wloss"])
        assert w not in by_model[r["model"]], f"duplicate wloss={w} for {r['model']}"
        by_model[r["model"]][w] = float(r[metric])
    diffs = {}
    for model, d in sorted(by_model.items()):
        assert set(d) == {0, 1}, f"{model} lacks a wloss 0/1 pair: {sorted(d)}"
        diffs[model] = round(d[1] - d[0], 6)
    return diffs


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--inp", default="outputs/tables/T0_shipped_checkpoints.csv")
    ap.add_argument("--out", default="outputs/tables/T1_shipped_signtest.csv")
    args = ap.parse_args()

    with open(args.inp, newline="") as fh:
        rows = list(csv.DictReader(fh))

    out = []
    for metric in METRICS:
        diffs = paired_differences(rows, metric)
        vals = list(diffs.values())
        n_pos = sum(v > 0 for v in vals)
        n_neg = sum(v < 0 for v in vals)
        n_zero = sum(v == 0 for v in vals)
        lo, hi, cov = median_ci(vals)
        out.append(dict(
            metric=metric, n_pairs=len(vals), n_nonzero=n_pos + n_neg, n_positive=n_pos,
            n_negative=n_neg, n_zero=n_zero,
            p_value_exact_two_sided=f"{sign_test_p(n_pos, n_neg):.6g}",
            median_difference=f"{median(vals):.3f}", min_difference=f"{min(vals):.3f}",
            max_difference=f"{max(vals):.3f}", median_ci_lower=f"{lo:.3f}",
            median_ci_upper=f"{hi:.3f}", median_ci_coverage=f"{cov:.4f}",
            n_abs_diff_le_rounding=sum(abs(v) <= ROUNDING for v in vals),
            direction="wloss=1 minus wloss=0",
            source="authors' shipped checkpoints, filename values, single runs"))

        print(f"\n{metric}: paired differences (wloss=1 - wloss=0)")
        for model, v in diffs.items():
            print(f"   {model:<14} {v:+.3f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)

    print("\nExact two-sided sign test (authors' single runs; 13 architectures share one split):")
    for r in out:
        print(f"   {r['metric']:<14} n={r['n_pairs']} (nonzero {r['n_nonzero']}), positive={r['n_positive']}, "
              f"negative={r['n_negative']}, p={r['p_value_exact_two_sided']}, "
              f"median={r['median_difference']} "
              f"[{float(r['median_ci_coverage']):.1%} CI {r['median_ci_lower']} to {r['median_ci_upper']}], "
              f"range {r['min_difference']} to {r['max_difference']}, "
              f"|d|<=0.001: {r['n_abs_diff_le_rounding']}")
    print(f"\nWrote {len(out)} rows to {args.out}")


if __name__ == "__main__":
    main()
