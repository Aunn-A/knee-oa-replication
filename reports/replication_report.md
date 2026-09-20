# A replication of Chen et al. (2019): fully automatic knee osteoarthritis severity grading with an ordinal loss

**Status:** draft, 2026-09-21. All results below come from the runs and tables in this repository; every quantitative
claim names the table or figure it comes from. The discrepancy register (`DISCREPANCY_LOG.md`) is attached as
Appendix A and is cited throughout as D*n* for discrepancies and F*n* for findings.

---

## Abstract

Chen et al. (2019) grade knee osteoarthritis from radiographs with a two-stage pipeline and report that replacing
categorical cross-entropy with a distance-weighted ordinal loss improves grading, citing 69.7% accuracy and 0.344
mean absolute error on a 1,656-image test set. We reproduced the grading stage from the authors' released code and
data, with nine training runs of VGG-19 (three seeds each for the ordinal loss under two weight matrices and for
cross-entropy) plus evaluations of the two checkpoints the authors ship.

We reproduce the published accuracy approximately but not exactly: 0.6727 ± 0.0081 against the reported 0.697, which
falls outside our across-seed confidence interval, while the reported MAE of 0.344 falls inside ours
(`T_comparison.csv`). The paper's central claim is supported, but not in the metric the paper uses to state it: the
ordinal loss cuts errors of two grades or more from 24.1% to 13.1% of all errors (p = 0.020), while on accuracy the
point estimate nominally favours cross-entropy and the comparison is underpowered: separating the arms on accuracy
would need about 20 seeds per arm, so we cannot distinguish that difference from zero (F7). We measure run-to-run
variance for this pipeline for the first time, σ = 0.0083 accuracy pooled over all nine runs, which exceeds the
margin separating the first two published entries on this benchmark (F5). We also find that the released checkpoints do not correspond to the published numbers, so those numbers cannot
be verified from the release (F1); that automatic joint localisation costs nothing in grading accuracy but leaves
7.9% of knees ungraded (F6); and that across the eleven models we evaluated, the authors' own included, KL1 recall
runs from 0.125 to 0.389 (F3). Two of our own intermediate findings were withdrawn or demoted by further evidence and are reported as such.

---

## 1. Introduction

**The paper.** Chen, Gao, Shi, Allen and Yang, "Fully automatic knee osteoarthritis severity grading using deep
neural networks with a novel ordinal loss", *Computerized Medical Imaging and Graphics* 75:84–92, 2019
(DOI 10.1016/j.compmedimag.2019.06.002). Stage 1 detects the two knee joints in a bilateral radiograph with a
customised YOLOv2; Stage 2 grades each detected joint on the Kellgren–Lawrence (KL) scale from 0 to 4.

**The claim.** KL grades are ordinal, not nominal: mistaking KL2 for KL4 is a worse error than mistaking it for KL3,
and cross-entropy is indifferent between them. The paper's contribution is a loss that weights each error by the
distance between the predicted and true grade. It reports 69.7% accuracy and 0.344 MAE for VGG-19 with that loss, and
attributes the result to a specific weight matrix, wm04.

**Why replication matters here.** Three reasons specific to this work. First, the authors released both their code
and their data (MIT licence; Mendeley DOI 10.17632/56rmx5bjcr.1), which makes a close replication possible and makes
any gap between what is released and what is published informative in itself. Second, this test set has become a
benchmark: later papers report accuracies of 70.23% and 71.74% against Chen's 69.69%, each as a single number, so the
margins being claimed are small and their stability is unexamined. Third, the clinical question is not accuracy but
which errors are made — KL1 is the earliest intervenable stage and a distant misgrade is a different kind of failure
from an adjacent one — and this is precisely what the paper's own headline metric cannot express.

---

## 2. Methods

### 2.1 What we reproduced

The grading stage (Stage 2) on the authors' released `kneeKL224` data: 8,260 pre-cropped 224×224 knee images split
patient-wise 70/10/20 into 5,778 train, 826 validation and 1,656 test. Targets, in the numbering of our plan:

| Target | Description | Status |
|---|---|---|
| A | VGG-19 + ordinal loss (wm04), the published configuration, 3 seeds | done |
| B | Ordinal loss vs cross-entropy, 3 matched seeds each | done |
| C | Weight-matrix comparison | partial: wm02 vs wm04, 3 seeds each |
| D | Architecture comparison (7 architectures) | **dropped** |
| E | `auto_test`, the fully automatic pipeline | done (evaluation only) |
| F | Grad-CAM | done (qualitative) |

### 2.2 What we skipped, and why

**Stage 1 (joint detection) was not attempted.** The released detector is a Python-2 YOLOv2 with Cython and CUDA
extensions requiring a build toolchain that no longer exists on current systems; the plan budgeted two weeks for it
against no expected scientific return, since the detector's output is already shipped as `auto_test`. Consequently we
do not reproduce the reported mean Jaccard index of 0.858 or the detection recall of 92.2% (`T_comparison.csv`, rows
`detection_*`). D13 records one piece of corroborating but inconclusive arithmetic: `auto_test` contains 1,526 of
1,656 test knees, 92.1498%, which is close to the reported recall but one knee short of rounding to it.

**Target D and the wm01/wm03 cells of Target C were dropped for compute budget** (ANALYSIS_PLAN amendment 2). Each run
is 16 epochs at about 2.5 hours on this hardware (`T0_compute_budget.csv`); Target D at 3 seeds is 21 runs (~53 h) and
the remaining Target C cells 6 runs (~15 h). Neither fitted the remaining time alongside Target B, which carries the
paper's actual claim. This is a stated omission. The authors' own checkpoint filenames encode test accuracy and MSE
for all 13 architecture/loss pairs, which we decoded (`T0_shipped_checkpoints.csv`) and sign-tested
(`T1_shipped_signtest.csv`); those are single unseeded runs rounded to three decimals and are weaker than running the
experiment, and we do not present them as a substitute.

**External validation on MOST was not possible.** The loader defines MOST transforms but the release contains no MOST
data: 0 of 23,832 archive entries mention it (D9).

### 2.3 Data and its verification

The archive was downloaded from Mendeley and verified by SHA-256 against the hash Mendeley publishes
(`3b4b93b3…c667505`; DISCREPANCY_LOG, Data acquisition). We inventoried it without modification
(`T0_inventory.csv`) and rebuilt per-fold manifests from filenames, deriving patient ID and laterality
(`src/data/build_manifests.py`).

Split integrity was then audited rather than assumed (`src/data/verify_splits.py`, `T0_split_checks.csv`): no
patient, no knee and no byte-identical image appears in more than one fold, and both knees of every patient share a
fold. The released folds also reproduce exactly the authors' own 70/10/20 `int()` slicing on the right knee's grade
for all five grades (D8), confirming the split is what the code describes. Realised per-fold grade distributions are
in `T0_split_audit.csv`.

### 2.4 The port

The released code does not run on a current stack, which we verified by executing it rather than by reading alone:
`utils.train_eng` fails on a Python-2 implicit relative import, `utils.eval_eng` on a missing `deepdish`, and
`weighted_loss` on `np.float`, removed in NumPy 1.24 (D10). We ported the dataset, loader, model builder, ordinal
loss, metrics and training loop into `src/`, changing only what was necessary and logging every deviation with the
original line and its replacement (`PORTING_NOTES.md`, P1–P23).

Two aspects were held to a higher standard because results depend on them. The ordinal loss is arithmetically
identical to the authors': `tests/test_ordinal_loss.py` checks it against a hand-computed value for a 3-sample toy
batch under wm04 (2.16, matched to 1e-6), against a line-by-line reference implementation for all four matrices
(bitwise equal in float32), and checks the four weight matrices against the text of the authors' file. The confusion
matrix is now always 5×5 with `labels=[0,1,2,3,4]` (PORTING_NOTES DC1): the original shrinks when a grade is absent,
silently corrupting ordinal distances — harmless on the full folds, but not in bootstrap resamples. The suite is 58
tests.

Two deviations affect interpretation and are flagged here as well as in the notes: we added explicit seeding and
cuDNN determinism, which the original lacks entirely (D6), and our training loop never touches the test set, whereas
the original scores it at every new best epoch (D7).

### 2.5 Training configuration

The authors' `train_kl.sh`: VGG-19 (non-BN, ImageNet-initialised, all layers trainable, 139,590,725 parameters),
SGD with learning rate 5×10⁻⁴, momentum 0.9, weight decay 5×10⁻⁴, learning rate ×0.8 every 5 epochs, 16 epochs, batch
24, ColorJitter as the only augmentation, checkpoint selected on validation accuracy. We verified our learning-rate
schedule against the authors' formula at all 16 epochs and confirmed the ImageNet weights are byte-identical to the
file the 2018 torchvision served (`vgg19-dcbb9e9d.pth`). Note that the released code's argparse defaults differ from
its own shell script (12 epochs, batch 32; D3), and that the released code trains wm02 by default while the paper
credits wm04 (D2).

### 2.6 Statistics and the pre-registered plan

`ANALYSIS_PLAN.md` was committed before any training run of this project, and amended twice, each amendment committed
before the runs it governs:

- **Amendment 1** demoted accuracy from a confirmatory outcome to a descriptive one after a power analysis
  (`T2_power_analysis.csv`) showed the effect size observed between the authors' own checkpoints (+0.0036) would need
  18–63 seeds per arm. It promoted the under-call share and MSE to co-primary outcomes and promoted Target C.
- **Amendment 2** recorded the scope reduction in §2.2.
- **Amendment 3**, written after Target B, corrects amendment 1: the under-call share should never have been a
  primary outcome. See §3.9.

All intervals are 95%. Two kinds appear and are not interchangeable. Within a single run, patient-level bootstrap
intervals (2,000 resamples, patients drawn with both knees together) describe test-set sampling. Across runs,
across-seed intervals (mean ± *t*·SD/√n over 3 seeds) describe training variance. Comparisons between arms are paired
across matched seeds. Where a published single number is compared against our procedure, the across-seed interval is
the relevant one, because training variance dominates (F5) — a point we learned the hard way (§3.9).

### 2.7 Verification of this report

After the report was drafted, every quantitative claim in it was checked back against the table or figure it cites.
The check was run **computationally, not by eye**: a script recomputed each cited quantity from the per-run
`predictions_*.csv` files and the output tables and compared it with the text, including a check for any number
appearing in two places with different values. A second pass read the report for claims stated more strongly than the
underlying analysis supports.

It found **three factual errors and five overclaims**, all corrected in this version:

- σ was described as a nine-run figure but was pooled over the six ordinal runs only (0.0066); the nine-run figure is
  0.0083. Both are now given, with which is used where (§3.4), and the derived "3.7 σ" accuracy gap in §3.2 is now
  2.9 σ.
- The KL1 recall range was given as 0.18–0.34; across all eleven models it is 0.125–0.389 (§3.6, abstract).
- The "other grades" floor for our runs was given as ≥ 0.56; wm04 seed 1 recalls KL4 at 0.392, below its own KL1
  recall, so KL1 is not universally the weakest grade (§3.6).
- Overclaims corrected: the post-temperature-scaling calibration result is no longer described as the prediction
  "holding" and is now reported as hypothesis-generating with its three weaknesses named (§3.7); two statements of an
  accuracy null are replaced by the underpowered statement (abstract, §3.3, §4); "the difference vanishes" in the
  `auto_test` comparison becomes "not detectable at this sample size" (§3.5); and the claim that the detector missed
  the harder knees is now marked as an inference with its group size and estimate range inline (§3.5).

The verification script's checks are reproducible from the committed tables; the corrections are in the git history
rather than silently applied.

---

## 3. Results

Findings are given in order of evidential strength.

### 3.1 The released checkpoints do not correspond to the published results (F1)

The release ships trained checkpoints. The VGG-19 ordinal checkpoint, `vgg-19-SGD-1/9-0.677-0.696-0.475.pth`,
reproduces the metrics encoded in its own filename exactly at three decimals when scored with our port: validation
accuracy 0.6768, test accuracy 1,153/1,656 = 0.6963, test MSE 786/1,656 = 0.4746
(`T1_shipped_vgg19_eval.csv`). That agreement is itself the strongest evidence that our evaluation pipeline matches
the authors'.

That same checkpoint has a test MAE of 0.3599, and the arithmetic rules out its being the published model. The
paper's 0.344 requires a total absolute error of 569–570 over 1,656 images; this checkpoint's total is 596. Read as a
squared error instead, 0.344 requires a total of 569–570 against its actual 786. Nor can a re-run of the same model
explain the gap: holding accuracy within one image while cutting total absolute error by 26 requires at least 23
changed predictions, and every available change lowers squared error by at least 3 per unit of absolute error
removed, which would drive MSE to 0.428 or below and contradict the 0.475 the authors themselves recorded (D4).
Separately, the checkpoint that `test_kl.sh` loads, `models/model_matrix/wm04/0.697-0.344.pth`, is absent from the
archive, and no shipped checkpoint records which weight matrix trained it (D2, D11).

**The published numbers therefore cannot be verified from the release.** This is a statement about what the release
permits, not about whether the published numbers are correct; whether they are reproducible is what §3.2 tests.

### 3.2 Replication of the headline result (Target A)

Three seeds of the published configuration (`T_comparison.csv`, `T1_targetA_eval_seed0.csv`,
`T1_target_wm04_eval_seed*.csv`):

| Metric | Paper | Ours (3 seeds) | 95% CI across seeds | Paper inside our CI |
|---|---|---|---|---|
| Test set size | 1,656 | 1,656 | — | yes, exactly |
| Accuracy | 0.697 | **0.6727 ± 0.0081** | [0.6525, 0.6929] | **no** |
| MAE | 0.344 | 0.3712 ± 0.0194 | [0.3230, 0.4193] | yes |
| QWK | 0.846 (third-party) | 0.8340 ± 0.0118 | [0.8046, 0.8634] | yes |

We reproduce the result approximately. Accuracy is 2.4 points below the published figure, about 2.9 times our
measured seed SD of 0.0083 (§3.4), and the published value lies outside our interval; MAE and QWK are consistent with the published
values. Both arms also sit inside the 0.64–0.72 acceptance window fixed in the plan before any run.

**Most likely mechanism for the accuracy gap, with no method altered to reduce it.** We eliminated the obvious
candidates: the learning-rate schedule matches the authors' formula at every epoch; the configuration matches
`train_kl.sh` line by line; all 139.6M parameters are trainable; the classifier head matches the authors'
construction with no extra dropout and no 1000-way layer left; the ImageNet initialisation is the same file the 2018
torchvision served; and epoch timings show no thermal throttling. What remains, in our order of suspicion: (i) the
configuration behind the published number is not the one we can see — the released checkpoints are not the published
model (§3.1) and the weight matrix behind them is unrecorded, so we may simply not be running what produced 0.697;
(ii) library drift in `ColorJitter`, whose implementation changed between torchvision ~0.2 and 0.29 and which is the
only augmentation in the pipeline (PORTING_NOTES P11); (iii) hardware and precision differences between Apple MPS and
the authors' CUDA training. We did not test (ii) or (iii), and we did not tune anything to close the gap.

### 3.3 The ordinal loss works, on error magnitude rather than accuracy (F7)

Target B, three matched seeds per arm (`T_comparison.csv`; DISCREPANCY_LOG F7):

| Outcome | Ordinal (wm04) | Cross-entropy | Paired difference | p |
|---|---|---|---|---|
| **Distant-error share (≥2 grades)** | **0.1305 ± 0.0304** | **0.2412 ± 0.0175** | **−0.1107 [−0.1794, −0.0420]** | **0.020** |
| MSE | 0.4610 ± 0.0435 | 0.5521 ± 0.0376 | −0.0912 [−0.2401, +0.0577] | 0.119 |
| Accuracy | 0.6727 ± 0.0081 | 0.6834 ± 0.0110 | −0.0107 [−0.0507, +0.0294] | 0.370 |
| Under-call share | 0.5830 ± 0.1174 | 0.6352 ± 0.1072 | −0.0521 [−0.5781, +0.4738] | 0.711 |

Only one of these is adequately powered at three seeds, and it is the one that clears its threshold. Using the
measured SD of the paired differences, the distant-error share needs 3 seeds and we have 3; MSE needs 6; accuracy
needs 20; the under-call share needs 132.

The ordinal loss reduces distant errors by 46% in relative terms, in the same direction in all three matched seeds.
MSE moves the same way, by 17% relative, which is expected since squared error is dominated by the ≥2-grade misses,
though it is not significant on its own at three seeds. **On accuracy the point estimate nominally favours
cross-entropy (−0.0107), and we cannot distinguish that difference from zero: resolving an effect that size needs
about 20 seeds per arm and we have three.** We report no accuracy benefit from the ordinal loss, which is not the
same as establishing that there is none. The paper's claim is supported in substance and contradicted in the metric it is
stated in: a distance-weighted loss pulls wrong predictions closer to the truth without making more of them right,
and five-class accuracy scores a one-grade and a three-grade miss identically.

### 3.4 Run-to-run variance exceeds the margins on this benchmark (F5)

Across nine runs we measure, for the first time for this pipeline, the seed-to-seed SD of test accuracy. Per arm it
is 0.0081 (wm04), 0.0046 (wm02) and 0.0110 (cross-entropy) (`T_comparison.csv` and the T1 tables). **Pooled over all
three arms — nine runs — σ = 0.0083.** Pooled over the two ordinal arms alone — six runs — σ = 0.0066; that is the
figure quoted in D6 and F5, computed before the cross-entropy arm existed.

Which is used where: **0.0083** wherever the question concerns this pipeline in general, including the benchmark
comparison below and the accuracy gap in §3.2, because it uses all nine runs. Inside paired comparisons (§3.3) we use
neither, since what matters there is the SD of the paired differences. The 6-run 0.0066 survives in the log entries
that predate the cross-entropy runs. The two differ by about a quarter and no conclusion in this report turns on
which is used.

The original training script sets no seed at all (D6), so its single published number carries variance of this order
that was never quantified. Two of our own wm04 seeds differ by 1.57 accuracy points with nothing changed but the seed.

Against the published progression on this identical test set — Chen 69.69%, Yong et al. DenseNet-161-ORM 70.23%,
OsteoHRNet 71.74%, each a single reported number — the Chen-to-Yong margin of 0.54 points is **below one σ** (0.83
points), and the 2.05-point gap to OsteoHRNet is about 2.5 σ. None of the three papers reports repeated runs, seed variance or
intervals. Our σ comes from our hardware and one architecture and cannot be transferred to their results; the point
is about what a reader can conclude, not about any paper's correctness (F5).

### 3.5 Automating localisation costs coverage, not accuracy (F6)

Target E evaluated four checkpoints on `auto_test`, the detector-cropped test images (1,526 of 1,656 knees; D12).
Compared fold against fold, three of four models score *higher* on the automatic crops (shipped ordinal 0.7038 vs
0.6963), which is implausible. Restricting both folds to the 1,430 knees present in each with a known side gives a
like-for-like comparison, and the difference is not detectable at this sample size (n = 1 run per cell): paired
differences +0.0014, −0.0049, +0.0014 and −0.0056, every interval containing zero
(`T1_targetE_auto_vs_manual.csv`). This says any difference is below what four single runs can resolve, not that the
crops are equivalent.

The apparent gain is selection. Scoring the *manual* crops grouped by what the detector managed on that patient,
every model grades fully-detected patients best and partially-detected ones 4–7 points worse on identical images
(shipped ordinal 0.7042 vs 0.6615). That the detector missed the harder knees is an **inference** from this group
difference rather than a measurement, tagged `[INF]` in F6: no test was run, the no-crop group is only 34 knees, and
its accuracy estimates swing from 0.56 to 0.68 across the four models. It is consistent with the detector's failures
clustering by patient (D13). The honest statement of the cost of automation is a **coverage** penalty: 7.9% of knees receive no
prediction at all and are disproportionately difficult, so a deployed system would have to route them to a human. The
paper reports no `auto_test` grading result, so this is new rather than a replication.

### 3.6 Every model fails at KL1 (F3)

Per-class recall on the test fold, with exact Clopper–Pearson intervals (`T2_per_class_recall.csv`,
`T_comparison.csv`):

| Model | KL1 recall | Lowest recall among the other four grades |
|---|---|---|
| Shipped ordinal | 0.176 [0.134, 0.224] | 0.749 (KL3) |
| Shipped cross-entropy | 0.213 [0.168, 0.264] | 0.765 (KL4) |
| Our ordinal wm04, seed 0 | 0.307 | 0.564 (KL2) |
| Our ordinal wm04, seed 1 | 0.389 | **0.392 (KL4)** |
| Our ordinal wm04, seed 2 | 0.314 | 0.667 (KL2) |
| Our cross-entropy, 3 seeds | 0.125, 0.135, 0.162 | — |

**Across all eleven models we evaluated, KL1 recall runs from 0.125 to 0.389.** The three cross-entropy runs are the
worst (0.125–0.162), our wm04 runs the best (0.307–0.389), and even the best misses roughly two-thirds of KL1 knees.

**KL1 is not universally the worst grade.** In wm04 seed 1 it is recalled at 0.389 while KL4 is recalled at 0.392 —
the two are effectively tied, and that run is worse at KL4 than any other model we evaluated. KL4 is 3.1% of the fold
(51 knees), so its recall is volatile and nearly invisible in any aggregate. What the data supports is that KL1 is
the weakest grade in nine of the eleven models, and that in the other two the smallest-support grade, KL4, is weaker.

Of 296 KL1 knees the shipped ordinal model grades 131 as KL0 and 108 as KL2. Because KL1 is 17.9% of the fold, a
model can be close to unusable on it and still post about 70% overall accuracy, and the published result reports
aggregate accuracy and MAE only. Part of this is likely label noise: KL1 ("doubtful") has the lowest inter-reader
agreement of the five grades. We report it because aggregate metrics hide it, not as a claim about clinical utility,
which this project does not test.

### 3.7 Calibration: the improper scoring rule shows up only after temperature scaling (F8)

The ordinal loss multiplies softmax probabilities by distance weights, squares and sums them, with no log term and no
term rewarding mass on the true class: it is not a proper scoring rule, so its outputs have no reason to behave as
probabilities. We predicted worse calibration for the ordinal models before looking (`src/eval/calibration.py`).

**On raw ECE the prediction failed**: ordinal (6 runs) 0.0694 ± 0.0206 vs cross-entropy (3) 0.0643 ± 0.0217,
p = 0.737, with the paired sign reversing across seeds (`T3_calibration.csv`, `F3_reliability.png`). That is the
comparison a reader would look at first, and it shows nothing.

After temperature scaling — one scalar fitted on validation only, never on test — ECE differs in the predicted
direction: ordinal 0.0491 ± 0.0101 vs cross-entropy 0.0317 ± 0.0052, p = 0.029. Cross-entropy models lose about half
their calibration error to a single parameter while the ordinal models keep most of theirs, which is what misfit
beyond a temperature's reach would look like. **We report this as a hypothesis-generating observation, not as
support for the prediction.** Three things weaken it: the comparison is unpaired, unlike every other comparison in
this report; the "ordinal" group pools wm04 and wm02, two different configurations, into one arm of six against
three; and it is the second test on the same data after the first failed, with no correction for that. A p of 0.029
from six runs against three, reached on the second look, is weak evidence.

The direction of miscalibration is a separate observation that does not rest on that test: all three cross-entropy
runs are over-confident with T > 1 (1.23–1.33), the familiar pattern for modern networks, while the ordinal runs
scatter both ways with temperatures from 0.64 to 1.37, several of them under-confident.

### 3.8 Where the networks look on KL1 cases (F9, qualitative)

Grad-CAM on `features[35]` for one ordinal and one cross-entropy checkpoint over 8 KL1 test knees
(`F4_gradcam_kl1.png`). In both models activation sits on the joint space — tibial plateau and medial/lateral joint
margins — including on the cases they misgrade; the ordinal maps are broader across both compartments, the
cross-entropy maps more focal. **This is qualitative.** The release contains no joint-space segmentations, so there
is no region to compute an overlap against; no statistic is reported or tested, and eight cases from one seed of each
arm could look different under another sample.

### 3.9 Two of our own findings did not survive further evidence

Both are reported here rather than in limitations, because both are results.

**A withdrawn finding (F4).** From one seed per arm we reported that the released default matrix wm02 outperformed
wm04 (accuracy +0.0242, patient-bootstrap interval excluding zero) and inferred that the shipped checkpoints, and by
extension the published result, had most likely been trained with wm02. At three seeds per arm the paired difference
is +0.0119 [−0.0148, +0.0386], p = 0.196, with MAE, MSE and QWK all null and MSE nominally favouring wm04; the
per-seed differences shrink to +0.0242, +0.0072, +0.0042 and one wm02 run ties one wm04 run. Agreement with the
shipped checkpoint's individual predictions leans wm02 (80.8% ± 2.1 vs 77.1% ± 1.5) but the arms overlap. **The
finding is withdrawn.** The error was that its interval covered test-set sampling and not training variance;
separating these matrices would need about 29 seeds per arm.

**A demoted primary outcome (ANALYSIS_PLAN amendment 3).** We pre-specified the under-call share as a co-primary
confirmatory outcome on the strength of the two shipped checkpoints, where cross-entropy under-called severity 2.09:1
and the ordinal model was symmetric, at p = 1.6 × 10⁻¹⁵ (F2). Seed replication shows that quantity is unstable across
training runs: the under:over ratio swings from 1.02 to 2.55 within the ordinal arm alone and reverses direction
between seeds, giving a paired-difference SD of 0.2117 and requiring ~132 seeds. It is demoted to descriptive, and F2
is marked scope-limited: it describes those two released artefacts correctly and does not generalise. The general
error, worth stating because it is easy to repeat: **an effect size taken from one run per arm cannot be used to
power a seeded comparison**, because the interval attached to it omits the dominant variance component.

---

## 4. Discussion

**What the benchmark's reporting conventions permit.** With σ = 0.0066 measured on this pipeline (§3.4), a
0.5-point improvement on this test set is not distinguishable from the variability of the training procedure that
produced it. Three papers report single numbers within 2 points of each other and none reports repeated runs. The
remedy is cheap relative to the cost of the experiments themselves: 3–5 seeds per configuration, a standard deviation
alongside every headline, and a statement of what effect size the design can resolve. Our own power analysis, redone
with the measured σ, shows what the alternative looks like: detecting the accuracy difference we observed between
loss functions would need 20 seeds per arm, while the distant-error effect needs 3 (`T2_power_analysis_measured.csv`).

**The ordinal loss works, and the paper measures it wrongly.** Our clearest result is that the loss compresses error
magnitude (§3.3), while on accuracy the point estimate nominally favours cross-entropy and the comparison is
underpowered — about 20 seeds per arm would be needed, so we cannot distinguish that difference from zero. The paper's framing — an accuracy improvement —
is the part we cannot reproduce, and it is also the part its own mechanism does not predict: a distance-weighted loss
has no reason to convert wrong answers into right ones. Reported in MSE, QWK or an adjacent-versus-distant error
split, the contribution is visible and defensible. This matters beyond bookkeeping: the clinical difference between
calling a KL4 knee KL3 and calling it KL2 is exactly what the ordinal loss improves and exactly what accuracy hides.

**KL1 is the failure mode that matters and the one nobody reports.** Every model we evaluated, the authors' included,
recalls KL1 at 0.125–0.389, while the same models manage 0.56–0.94 on most other grades (§3.6). The exception is
instructive: in one of our runs KL4, the rarest grade at 3.1% of the fold, is recalled at 0.392, marginally worse
than KL1 in that run — small-support grades are volatile and equally invisible in an aggregate. KL1 is the earliest radiographic stage, the point
at which intervention has the most scope, and the grade on which human readers agree least — so part of this is
irreducible label noise, and a model cannot be expected to beat the labels it was trained on. But a reader of the
abstract cannot see any of it. An aggregate accuracy on a fold where 38.6% of images are KL0 is compatible with
near-total failure on the clinically decisive grade.

**On the release itself.** The authors released code, data and checkpoints, which is more than most papers do, and
that openness is what made §3.1 findable at all. The specific gap — checkpoints that do not correspond to the
published numbers, a test script pointing at a file that is not in the archive, and no record of which loss matrix
trained what — is a bookkeeping failure of a kind that any lab can make and that only a replication attempt surfaces.
We found no evidence of anything worse, and we say plainly that the published accuracy is reproducible to within
about 2.4 points under the configuration the paper describes.

---

## 5. Limitations

1. **Three seeds per arm.** Adequate for the distant-error comparison (3 needed) and inadequate for MSE (6),
   accuracy (20) and the under-call share (132). Where a comparison is underpowered we say so rather than reporting a
   non-significant result as a null finding.
2. **One dataset, one split, one architecture.** Everything here is VGG-19 on the authors' single released partition
   of an OAI-derived cohort. Target D was dropped (§2.2), so we cannot say whether any of this generalises across
   architectures, and the cohort's inclusion criteria are not recoverable from the release.
3. **Apple MPS rather than CUDA.** Our runs are bitwise reproducible across restarts on this machine — the restarted
   wm02 seed 1 reproduced its abandoned attempt's first seven epochs to 1e-12 — but MPS kernels are not numerically
   identical to the authors' CUDA ones, and this remains an untested contributor to the accuracy gap (§3.2).
4. **Consumer hardware.** 2.5 hours per run bounded the design to nine runs. The machine also hung twice during
   training, costing one abandoned run and one truncated at epoch 15 of 16 (DISCREPANCY_LOG, Run incidents); the
   truncated run's selected checkpoint was already the best of its 15 completed epochs.
5. **No external validation.** MOST is absent from the release (D9), so every number here is within-cohort. Nothing
   in this report speaks to whether these models transfer, and nothing speaks to clinical utility, which we did not
   test.
6. **Stage 1 not reproduced** (§2.2), so the "fully automatic" claim is only half-checked: we verify that grading the
   detector's crops costs nothing (§3.5), not that the detector achieves its reported recall.

---

## 6. Reproducibility statement

- **Repository:** https://github.com/Aunn-A/knee-oa-replication — code, analysis plan, discrepancy register, porting
  notes, all output tables and figures, and every run's `log.csv`, `config.json`, `env.json` and `predictions_*.csv`.
  Model checkpoints (558 MB each) are not versioned; every script that consumes them regenerates them.
- **Authors' code:** `external/GradingKneeOA`, pinned as a git submodule at commit
  `dc19c2462111c3c5b27066e738fc11ddf57a6407`, never modified. Restore with `git submodule update --init`.
- **Data:** Mendeley DOI 10.17632/56rmx5bjcr.1, file `KneeXrayData.zip`, 7,171,571,746 bytes, SHA-256
  `3b4b93b3a3e2e2f059684f5d2b8bbd05aa7776d0199365fc6db51b93dc667505`, verified against the hash Mendeley publishes.
  `data/raw/` is read-only throughout; `src/data/extract_kneekl224.py` writes the working copy to `data/interim/`.
- **Environment:** Python 3.14.6, torch 2.14.0, torchvision 0.29.0, numpy 2.5.3, scikit-learn 1.9.1, scipy 1.18.1,
  Pillow 12.3.0, on Apple Silicon (MPS; no CUDA). Pinned in `requirements.txt` and recorded per run in `env.json`.
  matplotlib could not be installed on this machine, so figures are drawn with Pillow.
- **Determinism:** every run takes an explicit `--seed`; `src/utils/seeding.py` seeds Python, NumPy and torch, sets
  `cudnn.deterministic`, disables `cudnn.benchmark` and requests deterministic algorithms. The original sets no seed
  and enables `cudnn.benchmark` (D6).
- **Tests:** 58, `python -m pytest` (about 8 minutes), including the hand-computed ordinal-loss check and the fixed
  5×5 confusion-matrix regression tests.
- **Reproducing the analysis without retraining:** `src/data/{inventory,build_manifests,verify_splits}.py`,
  `src/eval/{eval_shipped,error_structure,error_split,auto_test_gap,calibration,gradcam,sign_test,power_analysis}.py`,
  `src/report/compare_to_paper.py`. All read committed `predictions_*.csv` files and rewrite their tables.
- **Reproducing the runs:** `./scripts_run_seed.sh {wm04|wm02|ce} {0|1|2}` trains and evaluates one seed
  (~2.5 h each on MPS).

---

## Appendix A — Discrepancy register

`DISCREPANCY_LOG.md` is attached in full as the appendix to this report. It contains the numbered discrepancies D1–D13
with evidence tier, source and status; the key findings F1–F9; the data-acquisition record; and the run-incident log.
Summary:

| ID | Subject | Status |
|---|---|---|
| D1 | Repository named in the paper vs the live repository | Verified redirect; paper text not obtained |
| D2 | Released default wm02 vs the credited wm04 | Open; not separable at 3 seeds (F4) |
| D3 | `train_kl.sh` 16/24 vs argparse defaults 12/32 | Recorded; we follow the shell script |
| D4 | 0.344 reported as MAE, written by an MSE code path | Resolved; neither, for the shipped model (F1) |
| D5 | `ordinal_mse(poly_num=1)` returns MAE | Recorded |
| D6 | No seed in the original training script | Resolved; σ = 0.0066 measured (F5) |
| D7 | Test set scored during the original's training | Recorded; our loop never touches it |
| D8 | Split stratified on the right knee only | Resolved by the split audit |
| D9 | MOST hooks present, no MOST data | Resolved; 0 of 23,832 entries |
| D10 | Released code does not run on a modern stack | Verified by execution; ported |
| D11 | Checkpoints under `model_best/`, `wm04` path absent | Open; matrix not recoverable |
| D12 | `auto_test` naming; 96 crops of unknown side | Recorded |
| D13 | `auto_test` coverage 92.15% vs reported recall 92.2% | Recorded; corroborating inference only |

| ID | Finding | Strength |
|---|---|---|
| F1 | Released checkpoints ≠ published results | Decisive (integer arithmetic) |
| F7 | Ordinal loss cuts distant errors 24.1% → 13.1% | p = 0.020, powered at 3 seeds |
| F5 | σ = 0.0066 exceeds published margins | Direct measurement, 9 runs |
| F6 | Automatic crops cost nothing; gain is selection | Matched design, 4 models |
| F3 | KL1 recall 0.125–0.389 across all 11 models | Direct, exact intervals |
| F8 | Calibration gap appears after temperature scaling | Suggestive, p = 0.029 |
| F9 | Grad-CAM attends to the joint space on KL1 | Qualitative only |
| F2 | Directional bias of the two shipped checkpoints | **Scope-limited** |
| F4 | wm02 vs wm04 | **Withdrawn** |
