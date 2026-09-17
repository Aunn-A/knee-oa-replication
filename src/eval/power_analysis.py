"""Power analysis for the loss-setting comparison (Target B), paired across seeds.

Design: each seed trains both arms (ordinal wm04 and cross-entropy); the test-set metric difference per seed is
one paired observation. Power is for a two-sided paired t-test at alpha = 0.05, computed exactly from the
non-central t distribution (no normal approximation), so small seed counts are handled correctly.

Three tables, all written to outputs/tables/T2_power_analysis.csv:
  max_detectable_sd   for a seed count, the largest seed-to-seed SD at which the target effect still reaches the
                      required power; also expressed in test images (of 1,656) to make the scale concrete
  seeds_required      for an assumed seed-to-seed SD, the seeds per arm needed, with MPS wall-clock hours
  observed_effects    the effects measured on the authors' two shipped VGG-19 checkpoints, and the seeds each
                      would need at an assumed SD

Inputs are assumptions, not measurements: seed-to-seed SD has never been measured for this pipeline (the original
training script sets no seed, DISCREPANCY_LOG D6). Target A's 5 seeds measure it for the first time; rerun this
script with --sigma set to the measured value once that is known.

Effect sizes come from single shipped checkpoints (one run per arm), so they carry patient-sampling uncertainty
and no training variance: treat them as the best available guess at the true effect, not as established values.

Timing: one epoch = 8.92 min measured on MPS (outputs/tables/T0_compute_budget.csv), 16 epochs per run.

Usage: python -m src.eval.power_analysis
"""

import argparse
import csv
import os

import numpy as np
from scipy import stats

OUT = "outputs/tables/T2_power_analysis.csv"
EPOCH_MIN, EPOCHS = 8.92, 16
SEED_COUNTS = [3, 5, 10, 20, 50]
SIGMAS = [0.002, 0.005, 0.0075, 0.010, 0.015, 0.020]
N_TEST = 1656
# measured on the two shipped VGG-19 checkpoints (T1_shipped_error_split.csv, T2_directional_bias.csv)
OBSERVED = [("accuracy", 0.0036), ("mse", 0.0223), ("distant_share_of_errors", 0.0214),
            ("under_call_share", 0.1850), ("mae", 0.0103)]


def power_paired(n, sd, delta, alpha):
    """Exact power of a two-sided paired t-test with n differences, SD sd, true mean delta."""
    if sd <= 0:
        return 1.0
    df, ncp = n - 1, delta / (sd / np.sqrt(n))
    crit = stats.t.ppf(1 - alpha / 2, df)
    return float(stats.nct.sf(crit, df, ncp) + stats.nct.cdf(-crit, df, ncp))


def seeds_required(sd, delta, alpha, power, nmax=100000):
    for n in range(2, nmax):
        if power_paired(n, sd, delta, alpha) >= power:
            return n
    return None


def max_detectable_sd(n, delta, alpha, power):
    lo, hi = 1e-8, 1.0
    for _ in range(200):
        mid = (lo + hi) / 2
        if power_paired(n, mid, delta, alpha) >= power:
            lo = mid
        else:
            hi = mid
    return lo


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--delta", type=float, default=0.0036, help="target accuracy difference (observed +0.0036)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.80)
    ap.add_argument("--sigma", type=float, default=0.010, help="assumed seed SD for the observed-effects table")
    ap.add_argument("--out", default=OUT)
    args = ap.parse_args()
    run_h = EPOCH_MIN * EPOCHS / 60
    rows = []

    print(f"paired design, two-sided alpha={args.alpha}, power={args.power:.0%}, target accuracy effect {args.delta:+.4f}")
    print(f"{'seeds/arm':>10}{'max detectable SD':>20}{'= test images':>15}{'MPS h (both arms)':>20}")
    for n in SEED_COUNTS:
        sd = max_detectable_sd(n, args.delta, args.alpha, args.power)
        h = n * 2 * run_h
        print(f"{n:>10}{sd:>20.5f}{sd * N_TEST:>15.1f}{h:>20.1f}")
        rows.append(dict(table="max_detectable_sd", metric="accuracy", effect=f"{args.delta:.4f}", seeds=n,
                         seed_sd=f"{sd:.5f}", sd_in_test_images=f"{sd * N_TEST:.1f}", mps_hours_both_arms=f"{h:.1f}",
                         power=args.power, alpha=args.alpha))

    print(f"\n{'assumed seed SD':>16}{'seeds/arm needed':>18}{'MPS h (both arms)':>20}{'days':>8}")
    for sd in SIGMAS:
        n = seeds_required(sd, args.delta, args.alpha, args.power)
        h = n * 2 * run_h
        print(f"{sd:>16.4f}{n:>18}{h:>20.1f}{h / 24:>8.1f}")
        rows.append(dict(table="seeds_required", metric="accuracy", effect=f"{args.delta:.4f}", seeds=n,
                         seed_sd=f"{sd:.4f}", sd_in_test_images=f"{sd * N_TEST:.1f}", mps_hours_both_arms=f"{h:.1f}",
                         power=args.power, alpha=args.alpha))

    print(f"\nobserved effects (shipped checkpoints), seeds needed at assumed seed SD {args.sigma}")
    print(f"{'metric':>26}{'effect':>10}{'seeds/arm':>11}{'MPS h':>9}")
    for name, eff in OBSERVED:
        n = seeds_required(args.sigma, abs(eff), args.alpha, args.power)
        h = n * 2 * run_h
        print(f"{name:>26}{eff:>+10.4f}{n:>11}{h:>9.1f}")
        rows.append(dict(table="observed_effects", metric=name, effect=f"{eff:+.4f}", seeds=n,
                         seed_sd=f"{args.sigma:.4f}", sd_in_test_images=f"{args.sigma * N_TEST:.1f}",
                         mps_hours_both_arms=f"{h:.1f}", power=args.power, alpha=args.alpha))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.out}")
    print("NOTE: seed SD is assumed, never measured for this pipeline (D6). Target A measures it; then rerun with --sigma.")


if __name__ == "__main__":
    main()
