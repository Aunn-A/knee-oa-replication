# Replication Report

*Draft. Sections are added as stages complete. Every quantitative claim cites its table or figure.*

## Results

### Released checkpoints versus published results (draft)

The authors' data release (Mendeley DOI 10.17632/56rmx5bjcr.1; SHA-256 verified) includes trained grading checkpoints, so before retraining we
evaluated the release's VGG-19 ordinal-loss checkpoint (`vgg19/vgg-19-SGD-1/9-0.677-0.696-0.475.pth`) on the 1,656-image test fold with our
port of the authors' loader, model and metrics. It reproduces the metrics encoded in its own filename exactly at three decimal places:
validation accuracy 0.677, test accuracy 0.696 (1,153/1,656; 95% patient-level bootstrap CI 0.672–0.720) and test mean squared error 0.475
(0.426–0.526). This agreement indicates the ported pipeline evaluates the checkpoint as the authors did. The same predictions give a test mean
absolute error of 0.3599 (0.331–0.391) (Table T1_shipped_vgg19_eval; Figure F1_shipped_confusion_matrix). The paper reports 0.697 accuracy and
0.344 MAE for VGG-19 with the ordinal loss. A value of 0.344 requires a total error of 569–570 across 1,656 images, whereas this checkpoint's
totals are 596 (absolute) and 786 (squared), so 0.344 is neither its MAE nor its MSE. Closing the gap would require at least 23 changed
predictions and would lower the MSE to at most 0.428, contradicting the 0.475 recorded for this checkpoint (DISCREPANCY_LOG D4). The 95% CI
for MAE contains 0.344, but that interval describes sampling of patients; whether two models are the same on a fixed set of images is an exact
question. We conclude that this released checkpoint is not the model behind the published 0.697 / 0.344. The authors' test script refers to a
checkpoint at `models/model_matrix/wm04/0.697-0.344.pth`, which is absent from the release (D11), and the loss weight matrix used for the
released ordinal-loss checkpoints is not recorded (D2, D11). The released checkpoints therefore do not correspond to the published results, and
the published numbers cannot be verified from the release. This is a statement about what the release allows us to check, not about the
correctness of the published results. Whether those results are reproducible is tested by retraining under the published configuration (Target A).

### Direction of errors (draft)

The two shipped VGG-19 checkpoints make almost the same number of test errors, 509 with cross-entropy and 503 with the ordinal loss, but they make
them in opposite directions (Table T2_directional_bias). Cross-entropy under-calls severity in 344 of its 509 directional errors and over-calls in
165, a ratio of 2.09 (95% CI 1.71–2.55) and an under-call share of 67.6% (Clopper-Pearson 63.3–71.6%), which an exact binomial test rejects as
symmetric (p = 1.6 × 10⁻¹⁵). The ordinal checkpoint's errors are indistinguishable from symmetric: 247 under-calls against 256 over-calls, a ratio
of 0.97 (0.80–1.18), under-call share 49.1% (44.4–54.1%), p = 0.72. Its mean signed error is +0.007 (−0.030 to +0.045) against −0.130 (−0.166 to
−0.093) for cross-entropy. The paired patient-bootstrap difference in the under-call share is −0.185 (−0.224 to −0.147); roughly 95 errors change
direction while the error count barely moves. This is the one comparison between the two shipped models where the difference is clearly larger than
patient-sampling noise: the accuracy difference (+0.004) and the adjacent-versus-distant shift both have intervals spanning zero
(Table T1_shipped_error_split). The asymmetry of the wm04 weight matrix penalises under-calling early disease more heavily than over-calling it
(adjusted weights 5 versus 4 for the KL0/KL1 pair), which fits this pattern, but the matrix used for the released checkpoint is not recorded
(DISCREPANCY_LOG D11) and a matrix-independent account also fits, since cross-entropy is pulled toward the majority grade while any
distance-weighted loss penalises probability mass on distant grades. The planned weight-matrix comparison (Target C) distinguishes them. The paper
reports no directional analysis, and this asymmetry is invisible in accuracy and MAE.

### Per-class recall and KL1 (draft)

Per-class recall (Table T2_per_class_recall) shows that both shipped checkpoints fail at KL1: recall 0.176 (95% CI 0.134–0.224) for the ordinal
model and 0.213 (0.168–0.264) for cross-entropy, against 0.67 or better for every other grade. Of 296 genuinely KL1 knees, the ordinal model grades
131 as KL0 and 108 as KL2; cross-entropy grades 158 as KL0 and 72 as KL2. Because KL1 is 17.9% of the test fold, a model can be nearly unusable at
this grade and still report about 70% overall accuracy, and the published result reports aggregate accuracy and MAE only. KL1 is the earliest
radiographic stage and also the grade on which human readers agree least, so some of this failure is likely label noise rather than model error;
our own runs will report per-class recall alongside the aggregates. This is an observation about what aggregate metrics hide, not a claim about
clinical utility, which this replication does not evaluate.

### Target A and the weight-matrix comparison: six runs (draft)

We trained VGG-19 under the authors' `train_kl.sh` configuration (16 epochs, batch 24, SGD lr 5×10⁻⁴, momentum 0.9, weight decay 5×10⁻⁴, learning
rate ×0.8 every 5 epochs, ImageNet initialisation, checkpoint selected on validation accuracy) with the ordinal loss under two weight matrices:
wm04, which the paper credits, and wm02, which the released code trains by default (DISCREPANCY_LOG D2). Three seeds each; each selected
checkpoint was evaluated once on the 1,656-image test set.

| Arm | Seed | Val peak (epoch) | Test accuracy | MAE | MSE | QWK | Macro-F1 |
|---|---|---|---|---|---|---|---|
| wm04 | 0 | 0.6610 (4) | 0.6636 [0.6395, 0.6884] | 0.3913 | 0.5048 | 0.8214 | 0.6397 |
| wm04 | 1 | 0.6538 (8) | 0.6793 [0.6570, 0.7017] | 0.3527 | 0.4179 | 0.8449 | 0.6389 |
| wm04 | 2 | 0.6574 (14) | 0.6751 [0.6504, 0.6987] | 0.3696 | 0.4601 | 0.8357 | 0.6763 |
| **wm04** | **mean ± SD** | | **0.6727 ± 0.0081** | 0.3712 ± 0.0194 | 0.4610 ± 0.0435 | 0.8340 ± 0.0118 | |
| wm02 | 0 | 0.6550 (7) | 0.6878 [0.6643, 0.7114] | 0.3623 | 0.4638 | 0.8394 | 0.6745 |
| wm02 | 1 | 0.6743 (6) | 0.6866 [0.6612, 0.7101] | 0.3635 | 0.4662 | 0.8395 | 0.6594 |
| wm02 | 2 | 0.6646 (7) | 0.6793 [0.6546, 0.7041] | 0.3841 | 0.5157 | 0.8226 | 0.6494 |
| **wm02** | **mean ± SD** | | **0.6846 ± 0.0046** | 0.3700 ± 0.0122 | 0.4819 ± 0.0293 | 0.8338 ± 0.0097 | |

Against the paper's 69.7% accuracy and 0.344 MAE: our wm04 arm, the configuration the paper describes, reaches 0.6727 ± 0.0081, about 1.9 standard
deviations below the reported accuracy, and 0.3712 ± 0.0194 MAE. Both arms fall inside the pre-registered acceptance window of 0.64–0.72
(ANALYSIS_PLAN, week-3 gate). We therefore reproduce the published result approximately but do not match it: the gap of roughly 2.4 accuracy points
is larger than our seed noise and remains unexplained, with the loss matrix ruled out as its cause below.

**Retraction of a provisional finding.** An earlier version of this analysis, based on a single seed per arm, reported that wm02 outperformed wm04
(accuracy +0.0242, patient-bootstrap CI excluding zero) and inferred that the released checkpoints, and by extension the published result, had most
likely been trained with wm02. **That finding is withdrawn.** At three seeds per arm the paired difference is +0.0119 (95% CI −0.0148 to +0.0386,
p = 0.196), and MAE, MSE and QWK show no difference at all, with MSE nominally favouring wm04. The per-seed accuracy differences were +0.0242,
+0.0072 and +0.0042: the seed-0 comparison was the largest of the three, and its confidence interval excluded zero only because that interval
covered test-set sampling and not training variance, which is the dominant source here. The two arms also overlap on per-image agreement with the
authors' shipped checkpoint (wm02 80.8% ± 2.1, wm04 77.1% ± 1.5). The correct conclusion is that this design cannot separate the two matrices:
detecting a difference of +0.0119 at 80% power would require about 29 seeds per arm. Which matrix produced the released checkpoints remains unknown
(D11), while D2's substantive point stands — the released code trains wm02 while the paper credits wm04, and no released artefact settles the
question. The retracted claim was ours, not the authors', and it is recorded in full in DISCREPANCY_LOG F4.

**Methods note: two interrupted runs.** The wm02 seed 1 run was abandoned at epoch 6 of 16 when a runaway process on the training machine drove the
load average to 19 and the machine had to be rebooted; because our training loop has no resume support, that seed was retrained from epoch 0, and
the restarted run reproduced the abandoned run's first seven epochs exactly (validation accuracy and training loss identical to 1×10⁻¹², confirming
that seeding is deterministic across restarts on this hardware). The wm02 seed 2 run was truncated by a second unexpected reboot after epoch 15 of
16; its selected checkpoint (epoch 7, the best of the 15 completed epochs) had already been written and was evaluated normally, so that run is
reported on 15 epochs rather than 16. Epochs 10–14 scored 0.631–0.650 on validation, below the selected epoch's 0.6646, so the missing epoch was
unlikely to have changed the selection, though this cannot be excluded. Both incidents are recorded in DISCREPANCY_LOG under Run incidents, and the
abandoned run's partial log is kept at `outputs/runs/incidents/`.

### Run-to-run variance and what it means for this benchmark (draft)

These six runs give the first measurement of seed-to-seed variance for this pipeline: pooled σ = 0.0066 test accuracy, or about 11 of 1,656 images
(wm04 0.0081, wm02 0.0046). The original training script sets no seed at all (D6), so the published single number carries variance of this order
that was never quantified. Placed against the published progression on this test set — Chen et al. 69.69%, Yong et al. DenseNet-161-ORM 70.23%,
OsteoHRNet 71.74%, each reported as a single number — the Chen-to-Yong improvement of 0.54 points is smaller than one standard deviation of our
run-to-run noise, while the 2.05-point gap to OsteoHRNet is about three. Two of our own wm04 seeds differ by 1.57 points with nothing changed but
the seed. None of the three papers reports repeated runs, seed variance or confidence intervals; that is the convention on this benchmark rather
than a fault of any one paper, and our σ was measured on different hardware and one architecture, so it cannot be transferred to their results. The
point is narrower and still worth making: on this dataset and split, differences below roughly 0.7 accuracy points cannot be distinguished from
seed noise, and improvements of that size are reported in the literature without the information a reader would need to judge them. Every accuracy
we report carries both a seed standard deviation and a patient-level confidence interval for that reason (DISCREPANCY_LOG F5).

### Target E: the cost of automatic joint localisation (draft)

The release includes `auto_test`, the test radiographs re-cropped by the authors' Stage-1 detector rather than from manual annotations. It contains
1,526 of the 1,656 test knees; the missing 130 are 17 patients for whom the detector found no knee and 96 for whom it found one (DISCREPANCY_LOG
D12). We evaluated four checkpoints on both folds: the two shipped VGG-19 models and our best-by-validation wm04 and wm02 runs.

Compared fold against fold, three of the four score marginally *higher* on the automatically cropped images (shipped wloss=1 0.7038 versus 0.6963;
our wm04 0.6710 versus 0.6636), which would perversely suggest that automating localisation improves grading. It does not: the two folds contain
different knees. Restricting both to the 1,430 knees present in each with a known side gives a like-for-like comparison, and the difference
vanishes — paired differences of +0.0014, −0.0049, +0.0014 and −0.0056, every 95% patient-bootstrap interval containing zero and every point
estimate below 0.6 accuracy points, comfortably inside the seed noise of 0.0066 we measured (Table T1_targetE_auto_vs_manual).

The whole-fold gain is a selection effect. Scoring the manual crops alone, grouped by what the detector achieved on that patient, every model
grades the fully detected patients best and the partially detected ones 4 to 7 accuracy points worse on identical images (for the shipped wloss=1
checkpoint, 0.7042 against 0.6615). The knees the detector missed were the harder ones, consistent with our earlier observation that its failures
cluster by patient and so point to whole-radiograph causes such as image quality or positioning (D13). `auto_test` is therefore a slightly easier
subset, and that, not better cropping, is what lifts its numbers.

The conclusion for the fully automatic pipeline is favourable but should be stated precisely. On the knees the detector finds, its crops cost
nothing measurable relative to manual annotation at this sample size. The cost of automation appears instead as coverage: 7.9% of knees receive no
prediction at all, and they are disproportionately the difficult cases, so a deployed system would need to route them to a human reader. The paper
reports no `auto_test` result for the grading stage (R10 in our reproduction target map was a gap), so this comparison is new rather than a
replication of a published number.

### Target B: the ordinal loss against cross-entropy (draft)

Target B is the paper's actual claim: that a distance-weighted ordinal loss grades better than categorical cross-entropy. We trained the
cross-entropy arm under the same configuration as Target A, three seeds matched to the ordinal runs, and compared them pairwise
(DISCREPANCY_LOG F7).

| Outcome | Ordinal (wm04) | Cross-entropy | Paired difference | p |
|---|---|---|---|---|
| **Distant-error share (\|d\| ≥ 2)** | **0.1305 ± 0.0304** | **0.2412 ± 0.0175** | **−0.1107 [−0.1794, −0.0420]** | **0.020** |
| MSE | 0.4610 ± 0.0435 | 0.5521 ± 0.0376 | −0.0912 [−0.2401, +0.0577] | 0.119 |
| Accuracy | 0.6727 ± 0.0081 | 0.6834 ± 0.0110 | −0.0107 [−0.0507, +0.0294] | 0.370 |
| Under-call share | 0.5830 ± 0.1174 | 0.6352 ± 0.1072 | −0.0521 [−0.5781, +0.4738] | 0.711 |

Only one of these comparisons is adequately powered at three seeds, and it is the one that clears its threshold. Using the measured standard
deviation of the paired differences, the distant-error share needs 3 seeds and we have 3; MSE needs 6; accuracy needs 20; the under-call share
needs 132.

**The ordinal loss reduces distant errors by 46% in relative terms**, from 24.1% to 13.1% of all errors, in the same direction in all three matched
seeds. MSE moves the same way, by 17% relative, which is expected since squared error is dominated by the ≥2-grade misses, though at three seeds
that comparison is not significant on its own. Accuracy shows no benefit: the point estimate leans towards cross-entropy by 0.011, not
significantly, and resolving a difference that small would take twenty seeds per arm.

The contribution is therefore real but is an effect on the *magnitude* of errors rather than on how many errors occur. A distance-weighted loss
pulls wrong predictions closer to the true grade; it does not make more predictions right. Five-class accuracy, the metric the paper leads with,
scores a one-grade miss and a three-grade miss identically and so cannot express this. The paper reports its contribution in a metric that cannot
show it, and claims an accuracy improvement that our replication does not reproduce. For knee OA grading the distinction is the clinically
meaningful one — calling a KL4 knee KL2 is a different failure from calling it KL3 — and our results support the ordinal loss on that ground more
firmly than the paper's own choice of evidence does.

**A correction to our own analysis plan.** We had pre-specified the under-call share as a co-primary outcome, on the strength of the two shipped
checkpoints, where the difference was large and its patient-bootstrap interval far from zero (DISCREPANCY_LOG F2). Seed replication showed that
outcome to be unstable across training runs: the under:over ratio swings from 1.02 to 2.55 within the ordinal arm alone and reverses direction
between seeds, giving a paired-difference standard deviation of 0.21. The error was ours: we estimated an effect size from one run per arm and used
it to power a seeded experiment, when a single-run interval captures sampling of the test set and not the training variance that such a design is
governed by. F2 stands as a description of those two released checkpoints and is marked scope-limited; the confirmatory weight in Target B rests on
the distant-error share instead (ANALYSIS_PLAN amendment 3).
