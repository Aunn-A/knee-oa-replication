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
