# Analysis Plan

Committed BEFORE any training run of this replication. See REPLICATION_PLAN.md section 6 for the original plan.

## Status of this document

**Amendment 1, 2026-09-17, made before any training run.** At the time of this commit no model has been trained
in this project: `outputs/runs/` contains only evaluations of the authors' own shipped checkpoints
(`shipped_vgg19_wloss1`, `shipped_vgg19_wloss0`), and `src/train/train.py` has never been run on real data
(only on synthetic data in `tests/test_train.py`, and one timing epoch with random weights written to a scratch
directory, `src/train/benchmark.py`). The git history shows this commit precedes the first Target A run.

**Why the amendment.** Evaluating the authors' shipped checkpoints (key findings F1–F3) and a power analysis
(`src/eval/power_analysis.py`, `outputs/tables/T2_power_analysis.csv`) changed what this study can answer. The
accuracy difference between loss settings is far too small to test with a feasible number of seeds, while two other
effects are large enough. Fixing the outcome hierarchy now, before any result exists, keeps the confirmatory claims
pre-specified rather than chosen after seeing our own numbers.

## Outcomes

### Accuracy is no longer a confirmatory outcome

Accuracy is reported **descriptively**, as a point estimate with a 95% patient-level bootstrap CI, alongside the
paper's 0.697, and with this statement attached wherever it appears:

> This comparison is underpowered. The loss-setting difference in accuracy observed on the authors' shipped
> checkpoints is +0.0036. Detecting it at 80% power in a paired design needs a seed-to-seed SD below 0.0021 at
> 5 seeds (about 3.5 of 1,656 test images); at a plausible SD of 0.005 or 0.010 it needs 18 or 63 seeds per arm,
> i.e. 86 or 300 hours of MPS time. We do not claim a null result from a non-significant accuracy difference.

Target A still compares our accuracy against the paper's 0.697 (does 0.697 fall inside our CI), which is a
replication check, not a powered hypothesis test.

### Primary confirmatory outcomes (Target B, ordinal wm04 vs cross-entropy)

1. **Under-call share**: the fraction of directional errors where predicted grade < true grade.
   Observed difference between the shipped checkpoints −0.185; needs 3 seeds per arm at SD 0.010.
2. **MSE** (`ordinal_mse`, `poly_num=2`). Observed difference −0.022; needs 4 seeds per arm at SD 0.010.

Both are tested paired across matched seeds, with a paired permutation test and a bootstrap CI on the mean
difference (REPLICATION_PLAN section 6). Two primary outcomes, so each is tested at alpha = 0.025 (Bonferroni);
both are reported whatever the result.

### Secondary outcomes

Accuracy (descriptive, above), MAE (10 seeds at SD 0.010; reported with a CI and a power note), distant-error
share (4 seeds), QWK, macro-F1, **per-class recall including KL1 (F3)**, calibration. Per-class recall is reported
for every run: aggregate accuracy hides that both shipped checkpoints recall KL1 at 0.18–0.21.

## Target A — 5 seeds, and what it is for

VGG-19, ordinal loss wm04, the authors' `train_kl.sh` configuration (16 epochs, batch 24, SGD lr 5e-4, momentum 0.9,
weight decay 5e-4, LR × 0.8 every 5 epochs), seeds 0–4, selection by validation accuracy, one test evaluation per
frozen run.

Beyond the replication check, Target A **measures seed-to-seed sigma for the first time**. The original training
script sets no seed at all (DISCREPANCY_LOG D6), so the published single number carries unquantified run-to-run
variance. Reporting sigma for accuracy, MAE, MSE and the under-call share is a finding in its own right, and it
converts the power analysis above from assumption to measurement. After Target A, `power_analysis.py` is rerun with
the measured sigma and the seed counts for Target B are set from it.

Gate (REPLICATION_PLAN section 9): accuracy in 0.64–0.72. Outside that, stop and debug rather than continue.

## Target C — promoted to a primary experiment

Target C (wm01, wm02, wm03, wm04 under one architecture and matched seeds) is promoted from ablation to a primary
experiment because it is **the only experiment that can separate the two explanations of F2**:

- **wm04-asymmetry explanation**: wm04 penalises under-calling early disease more than over-calling it
  (adjusted weights 5 vs 4 on the KL0/KL1 pair), so it should shift errors toward over-calling.
- **majority-class-drift explanation**: any distance-weighted loss penalises probability mass on distant grades and
  pulls predictions away from the majority grade (KL0, 38.6% of the test fold), so the shift would not need asymmetry.

wm01–wm03 are fully symmetric. If the under-call share falls by a similar amount under the symmetric matrices, the
asymmetry explanation is not needed; if only wm04 shifts it, the asymmetry explanation is supported. This is
pre-specified as a directional comparison of the under-call share across the four matrices, 3 seeds each, with
matched seeds and bootstrap CIs. The weight matrix behind the authors' shipped checkpoint is unrecorded (D11), so
this cannot be settled from released files.

## Amendment 2, 2026-09-20: stated scope reduction

**Dropped: Target D (architecture comparison) and the remaining weight matrices wm01 and wm03 (the rest of Target C).**

**Reason.** Compute budget on consumer hardware. Each run is 16 epochs at about 2.5 hours on Apple MPS (`outputs/tables/T0_compute_budget.csv`),
and the machine has hung twice during training in two days (DISCREPANCY_LOG, Run incidents), costing a further restart each time. Target D as
specified in REPLICATION_PLAN section 4 is 7 architectures; at 3 seeds each that is 21 runs, about 53 hours. Completing Target C would add 6 more
runs (wm01 and wm03, 3 seeds each), about 15 hours. Neither fits the remaining two days alongside Target B, which carries the paper's actual claim.

**What is lost, and what covers part of it.** Target D's question — which architecture grades best — is partly answered by evidence we already
have: the authors' released checkpoint filenames encode validation accuracy, test accuracy and test MSE for all 13 architecture/loss pairs, which
we decoded and analysed in `outputs/tables/T0_shipped_checkpoints.csv` and tested in `T1_shipped_signtest.csv`. Those are the authors' own single
runs, with no seed replication and values rounded to 3 decimals, so they are weaker than our own runs would be, and on our measured sigma of 0.0066
(F5) most of the gaps between architectures there are not separable from noise. They do establish the ordering the paper reports and that VGG-19 is
the best of the 13. For Target C, the two matrices we did run (wm04, wm02) already show no separable difference at 3 seeds (F4); wm01 and wm03 are
both symmetric, so the mechanism question F2 raises about asymmetry stays open rather than being answered.

**This is a stated omission, not a silent one.** The final report must list Target D and the wm01/wm03 cells as not attempted, with this reason,
and must not present the shipped-checkpoint analysis as a substitute for running them.

**Unchanged:** Target A (done, 3 seeds), Target B (the confirmatory comparison, next), Target E (auto_test, evaluation only, no training).

## Unchanged from REPLICATION_PLAN section 6

Primary dataset and split as released; patient-level bootstrap (2,000 resamples) for all CIs; the test set is
evaluated once per frozen configuration; no metric is reported without a CI; discrepancies are logged, never
tuned away.
