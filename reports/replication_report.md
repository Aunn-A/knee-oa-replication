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
