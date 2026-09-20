# Reproducibility of an Ordinal-Loss Deep Learning Model for Kellgren–Lawrence Grading of Knee Osteoarthritis

**A replication of Chen et al. (2019)**

*Draft manuscript, 21 September 2026*

Repository: https://github.com/Aunn-A/knee-oa-replication (v1.0)
All quantitative claims cite the table or figure they derive from. The discrepancy register is Appendix A; discrepancies are cited as D*n* and findings as F*n*.

---

## Abstract

**Background.** Chen et al. (2019) proposed a distance-weighted ordinal loss for automatic Kellgren–Lawrence (KL) grading of knee osteoarthritis from radiographs, reporting 69.7% five-class accuracy and 0.344 mean absolute error on a 1,656-image test set. The result has become a reference point on a public benchmark on which subsequent papers report single-number improvements of 0.5 to 2 percentage points. Neither the original study nor its successors report repeated training runs, seed variance, or interval estimates.

**Methods.** We reproduced the grading stage from the authors' released code (MIT) and data (Mendeley DOI 10.17632/56rmx5bjcr.1), porting the 2018 Python-2 implementation to a current stack with every deviation logged. We trained VGG-19 nine times: three seeds each for the ordinal loss under two candidate weight matrices, and three for categorical cross-entropy. We additionally evaluated the two VGG-19 checkpoints distributed with the release. The analysis plan was committed before any training run and amended three times, each amendment committed before the runs it governed.

**Results.** The published accuracy reproduces approximately but not exactly: 0.6727 ± 0.0081 against 0.697, which lies outside our across-seed interval, while the published MAE of 0.344 and third-party QWK of 0.846 lie inside ours. The paper's central claim is supported, but not in the metric used to state it. The ordinal loss reduced errors of two grades or more from 24.1% to 13.1% of all errors (paired difference −0.1107, 95% CI −0.1794 to −0.0420, p = 0.020), whereas on accuracy the point estimate nominally favoured cross-entropy and the comparison was underpowered by a factor of approximately seven. We measured seed-to-seed variance for this pipeline for the first time: σ = 0.0083 in test accuracy across nine runs, exceeding the 0.54-point margin separating the first two published entries on this benchmark. We further found that the distributed checkpoints do not correspond to the published metrics, that automatic joint localisation costs coverage rather than accuracy, and that KL1 recall ranged from 0.125 to 0.389 across all eleven models evaluated, the authors' own included.

**Conclusions.** The ordinal loss produces a real and clinically meaningful effect on error magnitude that the paper's headline metric cannot express. Five-class accuracy on this benchmark is reported at a precision that the underlying training procedure does not support. Two of our own intermediate findings were withdrawn or demoted by subsequent evidence and are reported in Results rather than as limitations.

**Keywords:** knee osteoarthritis, Kellgren–Lawrence grading, reproducibility, ordinal regression, deep learning, benchmark variance

---

## 1. Introduction

### 1.1 Clinical background

Knee osteoarthritis is among the leading causes of activity limitation and physical disability in older adults. Radiographic severity is conventionally scored on the Kellgren–Lawrence scale, a five-level ordinal system introduced in 1957 and still the reference standard in clinical trials and epidemiological cohorts [1]. Grades run from 0 (no radiographic features) through 1 (doubtful joint-space narrowing, possible osteophytic lipping) to 4 (marked narrowing, large osteophytes, definite subchondral sclerosis and bone-end deformity).

Two properties of this scale shape everything that follows. First, the grades are ordered rather than nominal: the distance between a prediction and the truth carries meaning, and mistaking KL2 for KL4 is a materially different failure from mistaking it for KL3. Second, the scale is applied by visual inspection and agreement between readers is imperfect. The KL1 descriptor is a particular problem: major epidemiological cohorts have used five materially different wordings of the original grades [14], and when those wordings are applied to the same radiographs, reproducibility between observers is poor [15]. Disagreement concentrates at the boundary between KL0, KL1 and KL2, where the criteria turn on whether a feature is "doubtful" or "definite". Any automated grader is therefore estimating a noisy target, and its ceiling is set partly by the labels rather than by the model.

### 1.2 Automated KL grading and the emergence of a benchmark

Deep learning approaches to KL grading matured rapidly after 2016. Tiulpin et al. [2] introduced a Siamese convolutional network exploiting the bilateral symmetry of the knee, reporting 66.71% average multi-class accuracy and quadratic-weighted kappa of 0.83, and released their code. Chen et al. [3] followed with a two-stage pipeline: a single-anchor YOLOv2 detector [4] locating both knee joints in a bilateral radiograph, then a fine-tuned ImageNet-pretrained classifier [5,6] grading each cropped joint.

Chen et al.'s methodological contribution was not the architecture but the objective. Because KL grades are ordinal, they argued, categorical cross-entropy is mis-specified: it assigns identical penalty to every error regardless of distance. They replaced it with a loss weighting each error by a matrix of grade-distance penalties, and reported 69.7% accuracy and 0.344 MAE for VGG-19 under that loss, attributing the result to a specific weight matrix designated wm04.

Critically for this work, Chen et al. released not only their code but a preprocessed derivative of the Osteoarthritis Initiative cohort: 8,260 pre-cropped 224×224 knee-joint images with KL labels and a fixed patient-wise partition [7]. That release turned their test fold into a de facto public benchmark. Subsequent work reports on the identical 1,656-image fold, with OsteoHRNet [8] quoting Chen at 69.69%, a DenseNet-161 with an ordinal regression module [16] at 70.23%, and its own result at 71.74%. The 70.23% figure is as tabulated by Jain et al. [8]; we could not obtain the primary paper's full text to confirm that it reports that value for this test fold (see the note on references).

### 1.3 Rationale for replication

Three features of this literature make it an unusually informative replication target.

The release is unusually complete. Code, data, and trained checkpoints are all public, which makes a close reproduction feasible and makes any discrepancy between what is released and what is published diagnostic rather than merely inconvenient.

The reported margins are small and their stability is unexamined. The progression above spans 2.05 percentage points across three papers. None reports a repeated run, a standard deviation, or an interval. Whether those margins exceed the variability of the training procedures that produced them has never been tested, because nobody has measured that variability.

The clinical question is not the reported one. What matters for a grading aid is not how often it is exactly right but how it fails: whether errors are adjacent or distant, whether they systematically under- or over-call severity, and whether the model is usable at KL1, the earliest stage at which intervention has scope. Five-class accuracy is blind to all of this by construction.

### 1.4 Objectives

We set out to (i) reproduce the published grading result under the configuration the paper describes; (ii) test the paper's central claim that the ordinal loss outperforms cross-entropy, on pre-specified outcomes with explicit power analysis; (iii) quantify seed-to-seed variance for this pipeline; and (iv) characterise the error structure that aggregate metrics conceal.

---

## 2. Methods

### 2.1 Scope

We reproduced the grading stage on the authors' released `kneeKL224` data: 8,260 pre-cropped 224×224 knee images, partitioned patient-wise 70/10/20 into 5,778 training, 826 validation and 1,656 test images.

**Table 1.** Analysis targets and status.

| Target | Description | Status |
|---|---|---|
| A | VGG-19 + ordinal loss (wm04), published configuration, 3 seeds | Completed |
| B | Ordinal loss vs. cross-entropy, 3 matched seeds each | Completed |
| C | Weight-matrix comparison | Partial: wm02 vs. wm04, 3 seeds each |
| D | Architecture comparison | Dropped (§2.2) |
| E | `auto_test`, fully automatic pipeline | Completed (evaluation only) |
| F | Grad-CAM | Completed (qualitative) |

### 2.2 Deliberate omissions

**Stage 1 (joint detection) was not attempted.** The released detector is a Python-2 YOLOv2 with Cython and CUDA extensions requiring a build toolchain no longer available on current systems. We budgeted two weeks against no expected scientific return, since the detector's output ships as the `auto_test` fold. We therefore do not reproduce the reported mean Jaccard index of 0.858 or detection recall of 92.2%. One piece of corroborating but inconclusive arithmetic is recorded as D13: `auto_test` contains 1,526 of 1,656 test knees (92.1498%), close to the reported recall but one knee short of rounding to it.

**Target D and the wm01/wm03 cells of Target C were dropped for compute budget** (analysis plan, amendment 2). Each run is 16 epochs at approximately 2.5 hours on the available hardware; Target D at three seeds is 21 runs and the remaining Target C cells six. Neither fitted alongside Target B, which carries the paper's actual claim. The authors' checkpoint filenames encode test accuracy and MSE for all 13 architecture/loss pairs, which we decoded and sign-tested; these are single unseeded runs rounded to three decimals, weaker than running the experiment, and we do not present them as a substitute.

**External validation was not possible.** The loader defines transforms for the MOST cohort but the release contains no MOST data: 0 of 23,832 archive entries reference it (D9).

### 2.3 Data acquisition and verification

The archive was retrieved from Mendeley and verified by SHA-256 against the publisher's hash. We inventoried it without modification and rebuilt per-fold manifests from filenames, deriving patient identifier and laterality.

Split integrity was audited rather than assumed. No patient, no knee, and no byte-identical image appears in more than one fold, and both knees of every patient share a fold. The released folds reproduce exactly the authors' own stratified slicing on the right knee's grade for all five grades (D8), confirming the partition matches its description. Because knee osteoarthritis is frequently bilateral and a patient's two knees are correlated, patient-level rather than image-level partitioning is the condition under which any of these accuracies are interpretable; we verified it programmatically with assertions that halt execution rather than warn.

### 2.4 Code porting

The released code does not execute on a current stack, which we established by running it rather than by inspection: `utils.train_eng` fails on a Python-2 implicit relative import, `utils.eval_eng` on a missing `deepdish` dependency, and `weighted_loss` on `np.float`, removed in NumPy 1.24 (D10). We ported the dataset class, loader, model builder, ordinal loss, metrics, and training loop, changing only what execution required and logging every deviation with the original line and its replacement (P1–P23).

Two components were held to a stricter standard because the results depend on them.

The ordinal loss was verified arithmetically identical to the original: against a hand-computed value for a three-sample toy batch under wm04 (2.16, matched to 1×10⁻⁶), against a line-by-line reference implementation for all four candidate matrices (bitwise equal in float32), and by checking each matrix against the text of the authors' source. A dedicated test confirms the loss indexes the true label's *row* rather than its column, since the matrices are near-symmetric and a transposition would train silently.

The confusion matrix was changed to emit a fixed 5×5 with explicit labels. The original shrinks when a grade is absent from the sample, silently corrupting ordinal distance calculations. This is harmless on full folds but not in bootstrap resamples, where a grade may be missing by chance.

Two deviations affect interpretation. We added explicit seeding and deterministic algorithms, which the original lacks entirely (D6), and our training loop never touches the test set, whereas the original scores it at every new best validation epoch (D7).

### 2.5 Training configuration

Following the authors' shell script: VGG-19 without batch normalisation, ImageNet-initialised, all 139,590,725 parameters trainable; SGD with learning rate 5×10⁻⁴, momentum 0.9, weight decay 5×10⁻⁴; learning rate scaled by 0.8 every five epochs; 16 epochs; batch size 24; colour jitter as the sole augmentation; checkpoint selected on validation accuracy.

We verified the realised learning rate against the authors' formula at all 16 epochs, confirmed both implementations index epochs from zero, and confirmed the ImageNet initialisation is byte-identical to the file served by the 2018 torchvision release. Two documented inconsistencies in the original are noted: its argparse defaults differ from its own shell script (12 epochs, batch 32; D3), and the released code trains wm02 by default while the paper credits wm04 (D2).

### 2.6 Statistical analysis and pre-registration

The analysis plan was committed to version control before any training run and amended three times, each amendment committed before the runs it governed.

Amendment 1 demoted accuracy from confirmatory to descriptive after a power analysis showed the effect size observed between the authors' own checkpoints (+0.0036) would require 18 to 63 seeds per arm depending on the assumed variance. It promoted the under-call share and MSE to co-primary outcomes. Amendment 2 recorded the scope reduction in §2.2. Amendment 3, written after Target B, corrects amendment 1: the under-call share should not have been a primary outcome (§3.9).

All intervals are 95%. Two distinct kinds appear and are not interchangeable. *Within* a single run, patient-level bootstrap intervals (2,000 resamples, patients drawn with both knees together) describe test-set sampling variability. *Across* runs, intervals of the form mean ± *t*·SD/√n over three seeds describe training variability. Comparisons between arms are paired across matched seeds. Where a published single number is compared against our procedure, the across-seed interval is the relevant one, because training variance dominates. We arrived at that rule by making the opposite error first (§3.9).

### 2.7 Verification of this manuscript

After drafting, every quantitative claim was checked against its cited source computationally rather than by eye: a script recomputed each cited quantity from the per-run prediction files and output tables, compared it with the text, and flagged any value appearing in two places with different magnitudes. A second pass read for claims stated more strongly than the underlying analysis supports.

The first pass found three factual errors and five overclaims. σ had been described as a nine-run figure but pooled only the six ordinal runs; KL1 recall range was understated at both ends; and a floor claim for non-KL1 grades was contradicted by one run. The overclaims were: a calibration result described as confirming its prediction; two statements of an accuracy null from an underpowered comparison; a difference described as vanishing when it was merely undetectable; and an inference about detector behaviour stated as measurement. All were corrected.

A second verification, run during restructuring by diffing every number in the restructured draft against the previous version, found **four further propagation failures**: the superseded σ of 0.0066 had survived in three places — the Discussion opener (§4.1) and the D6 and F5 rows of Appendix A — and the corrected recall floor had survived in §4.3. The first pass had corrected those quantities where they were defined but not everywhere they were repeated. All four are corrected here.

That pattern is worth naming, since this section exists to report the verification: correcting a number at its source does not correct the places that restate it, and a summary table is exactly where a superseded value survives unnoticed. The corrections are in version history rather than silently applied.

---

## 3. Results

Findings are presented in descending order of evidential strength.

### 3.1 The distributed checkpoints do not correspond to the published results (F1)

The release includes trained checkpoints. The VGG-19 ordinal checkpoint reproduces the metrics encoded in its own filename exactly at three decimal places when scored with our port: validation accuracy 0.6768, test accuracy 1,153/1,656 = 0.6963, test MSE 786/1,656 = 0.4746. That agreement is the strongest available evidence that our evaluation pipeline matches the authors'.

The same checkpoint has a test MAE of 0.3599, and integer arithmetic rules out its being the published model. The reported 0.344 requires a total absolute error of 569 to 570 across 1,656 images; this checkpoint's total is 596. Interpreted instead as a squared error, 0.344 requires a total of 569 to 570 against an actual 786. Nor can run-to-run variation of the same configuration explain the gap: holding accuracy within one image while reducing total absolute error by 26 requires at least 23 changed predictions, and every available change reduces squared error by at least 3 per unit of absolute error removed, which would drive MSE to 0.428 or below and contradict the 0.475 the authors themselves recorded (D4).

Separately, the checkpoint the authors' own test script loads — at path `models/model_matrix/wm04/0.697-0.344.pth` — is absent from the archive, and no distributed checkpoint records which weight matrix trained it (D2, D11).

The published numbers therefore cannot be verified from the release. This is a statement about what the release permits, not about whether those numbers are correct; §3.2 addresses reproducibility.

### 3.2 Reproduction of the headline result (Target A)

**Table 2.** Published values against three seeds of the published configuration.

| Metric | Published | This study (3 seeds) | 95% CI across seeds | Published value within our CI |
|---|---|---|---|---|
| Test set size | 1,656 | 1,656 | — | Exact match |
| Accuracy | 0.697 | **0.6727 ± 0.0081** | 0.6525 – 0.6929 | **No** |
| MAE | 0.344 | 0.3712 ± 0.0194 | 0.3230 – 0.4193 | Yes |
| QWK | 0.846 (third-party) | 0.8340 ± 0.0118 | 0.8046 – 0.8634 | Yes |

The result reproduces approximately. Accuracy falls 2.4 points below the published figure, approximately 2.9 times our measured seed standard deviation of 0.0083 (§3.4), and the published value lies outside our interval. MAE and QWK are consistent with the published values. All runs fall inside the 0.64–0.72 acceptance window fixed in the analysis plan before any training.

The pattern is specific and worth stating plainly: our models are approximately as good at keeping errors close to the truth, and worse at getting answers exactly right.

**Candidate mechanisms, with no method altered to reduce the gap.** We eliminated the obvious explanations. The learning-rate schedule matches the authors' formula at every epoch. The configuration matches their shell script line by line. All 139.6M parameters are trainable. The classifier head matches their construction, with no residual 1000-way layer and no added dropout. The ImageNet initialisation is the same file the 2018 torchvision served. Epoch timings show no thermal throttling.

Three candidates remain, in our order of suspicion. First, the configuration behind the published number may not be the one visible to us: the distributed checkpoints are not the published model (§3.1) and the weight matrix that produced them is unrecorded. Second, library drift in the colour-jitter implementation, which changed between torchvision ~0.2 and 0.29 and is the only augmentation in the pipeline (P11). Third, hardware and precision differences between Apple MPS and the authors' CUDA training. We tested neither the second nor the third, and we tuned nothing to close the gap.

### 3.3 The ordinal loss acts on error magnitude, not accuracy (F7)

**Table 3.** Target B, three matched seeds per arm.

| Outcome | Ordinal (wm04) | Cross-entropy | Paired difference [95% CI] | p | Seeds required |
|---|---|---|---|---|---|
| **Distant-error share (≥2 grades)** | **0.1305 ± 0.0304** | **0.2412 ± 0.0175** | **−0.1107 [−0.1794, −0.0420]** | **0.020** | **3** |
| MSE | 0.4610 ± 0.0435 | 0.5521 ± 0.0376 | −0.0912 [−0.2401, +0.0577] | 0.119 | 6 |
| Accuracy | 0.6727 ± 0.0081 | 0.6834 ± 0.0110 | −0.0107 [−0.0507, +0.0294] | 0.370 | 20 |
| Under-call share | 0.5830 ± 0.1174 | 0.6352 ± 0.1072 | −0.0521 [−0.5781, +0.4738] | 0.711 | 132 |

Exactly one outcome is adequately powered at three seeds, and it is the one that clears its threshold. Required seed counts are computed from the measured standard deviation of the paired differences.

The ordinal loss reduced distant errors by 46% in relative terms, in the same direction in all three matched seeds. MSE moved consistently, by 17% relative, which follows mechanically since squared error is dominated by errors of two grades or more, though it does not reach significance at three seeds.

On accuracy the point estimate nominally favoured cross-entropy (−0.0107), and we cannot distinguish that difference from zero: resolving an effect of that magnitude requires approximately 20 seeds per arm and we have three. We report no accuracy benefit from the ordinal loss, which is not the same as establishing that there is none.

The paper's claim is supported in substance and contradicted in the metric used to state it. A distance-weighted objective pulls incorrect predictions closer to the truth without converting more of them into correct ones, and five-class accuracy scores a one-grade and a three-grade miss identically.

### 3.4 Run-to-run variance exceeds the margins reported on this benchmark (F5)

Across nine runs we measured, for the first time for this pipeline, the seed-to-seed standard deviation of test accuracy. By arm it is 0.0081 (wm04), 0.0046 (wm02) and 0.0110 (cross-entropy). **Pooled across all nine runs, σ = 0.0083.** Pooled across the six ordinal runs alone, σ = 0.0066; that is the figure recorded in D6 and F5, computed before the cross-entropy arm existed.

We use 0.0083 wherever the question concerns the pipeline in general, including the benchmark comparison below and the accuracy gap in §3.2, because it draws on all nine runs. Within paired comparisons (§3.3) neither applies, since what matters there is the standard deviation of the paired differences. The 6-run figure survives only in log entries predating the cross-entropy runs. The two differ by roughly a quarter and no conclusion in this report turns on which is used.

The original training script sets no seed and enables non-deterministic kernel autotuning (D6), so its single published number carries variance of this order that was never quantified. Two of our own wm04 seeds differ by 1.57 accuracy points with nothing changed but the seed.

Against the published progression on this identical test fold — Chen 69.69%, a DenseNet-161 with an ordinal regression module at 70.23% [16], OsteoHRNet at 71.74% [8], each a single reported number — the first margin of 0.54 points is **below one σ**, and the 2.05-point gap to the third is approximately 2.5 σ. None of the three reports repeated runs, seed variance, or intervals.

Our σ derives from our hardware and one architecture and cannot be transferred directly to their results. The point concerns what a reader can conclude from the reporting convention, not the correctness of any individual paper.

### 3.5 Automating localisation costs coverage, not accuracy (F6)

Target E evaluated four checkpoints on `auto_test`, the detector-cropped test images (1,526 of 1,656 knees; D12).

Compared fold against fold, three of four models score *higher* on the automatic crops (distributed ordinal model: 0.7038 vs. 0.6963), which is implausible on its face. Restricting both folds to the 1,430 knees present in each with a known side gives a like-for-like comparison, in which the difference is not detectable at this sample size (n = 1 run per cell): paired differences of +0.0014, −0.0049, +0.0014 and −0.0056, every interval containing zero. This establishes that any difference falls below what four single runs can resolve, not that the crops are equivalent.

The apparent gain is a selection effect. Scoring the *manual* crops grouped by what the detector achieved for that patient, every model grades fully-detected patients best and partially-detected patients 4 to 7 points worse on identical images (distributed ordinal model: 0.7042 vs. 0.6615). That the detector failed on harder knees is an **inference** from this group difference rather than a measurement, tagged accordingly: no test was performed, the no-crop group comprises only 34 knees, and its accuracy estimates range from 0.56 to 0.68 across the four models. It is consistent with the detector's failures clustering by patient rather than by knee (D13).

The defensible statement of the cost of automation is a coverage penalty. Of test knees, 7.9% receive no prediction at all and are disproportionately difficult, so a deployed system would need to route them to human review. The original paper reports no `auto_test` grading result, so this is a new measurement rather than a reproduction.

### 3.6 Every model fails at KL1 (F3)

**Table 4.** Per-class recall on the test fold, with exact Clopper–Pearson intervals where computed.

| Model | KL1 recall | Lowest recall among the other four grades |
|---|---|---|
| Distributed ordinal | 0.176 [0.134, 0.224] | 0.749 (KL3) |
| Distributed cross-entropy | 0.213 [0.168, 0.264] | 0.765 (KL4) |
| Ordinal wm04, seed 0 | 0.307 | 0.564 (KL2) |
| Ordinal wm04, seed 1 | 0.389 | **0.392 (KL4)** |
| Ordinal wm04, seed 2 | 0.314 | 0.667 (KL2) |
| Cross-entropy, 3 seeds | 0.125, 0.135, 0.162 | — |

Across all eleven models evaluated, KL1 recall ranges from 0.125 to 0.389. The cross-entropy runs are worst (0.125–0.162), our wm04 runs best (0.307–0.389), and even the best misses roughly two-thirds of KL1 knees.

KL1 is not universally the weakest grade. In wm04 seed 1 it is recalled at 0.389 while KL4 is recalled at 0.392; the two are effectively tied, and that run is worse at KL4 than any other model evaluated. KL4 constitutes 3.1% of the fold (51 knees), so its recall is volatile and nearly invisible in any aggregate. What the data support is that KL1 is the weakest grade in nine of eleven models, and that in the remaining two the smallest-support grade is weaker still.

Of 296 KL1 knees, the distributed ordinal model grades 131 as KL0 and 108 as KL2. Because KL1 constitutes 17.9% of the fold, a model can be close to unusable on it while still posting approximately 70% aggregate accuracy, and the published result reports aggregate accuracy and MAE only.

Some portion of this is likely label noise. KL1 is defined by "doubtful" change, its wording differs between the cohorts that use the scale [14], and reproducibility across those wordings is poor [15]; a model cannot exceed the reliability of its targets. We have not, however, measured reader agreement on this fold, and the studies cited do not report reliability separately for each grade, so we cannot quantify how much of the KL1 failure is label noise and how much is model failure. We report the finding because aggregate metrics conceal it, not as a claim about clinical utility, which this study does not test.

### 3.7 Calibration: an effect visible only after temperature scaling (F8)

The ordinal loss multiplies softmax probabilities by distance weights, squares, and sums, with no logarithmic term and no term rewarding probability mass on the true class. It is not a proper scoring rule, so its outputs have no principled reason to behave as probabilities. We recorded a prediction of worse calibration for the ordinal models before examining the data.

**On raw expected calibration error the prediction failed.** Ordinal (6 runs) 0.0694 ± 0.0206 versus cross-entropy (3 runs) 0.0643 ± 0.0217, p = 0.737, with the paired sign reversing across seeds. That is the comparison a reader would examine first, and it shows nothing.

After temperature scaling — a single scalar fitted on validation only, never on test [9] — ECE differs in the predicted direction: ordinal 0.0491 ± 0.0101 versus cross-entropy 0.0317 ± 0.0052, p = 0.029. Cross-entropy models shed roughly half their calibration error to one parameter while the ordinal models retain most of theirs, consistent with misfit beyond a temperature's reach.

We report this as a hypothesis-generating observation rather than as support for the prediction. Three features weaken it: the comparison is unpaired, unlike every other comparison in this report; the ordinal group pools wm04 and wm02, two different configurations, into a single arm of six against three; and it is a second test on the same data after the first failed, with no correction applied. A p-value of 0.029 from six runs against three, reached on the second look, is weak evidence.

The direction of miscalibration is a separate observation not resting on that test. All three cross-entropy runs are over-confident, with fitted temperatures from 1.23 to 1.33, the familiar pattern for modern networks. The ordinal runs scatter in both directions, with temperatures from 0.64 to 1.37 and several under-confident, which is unusual.

### 3.8 Attention on KL1 cases (F9, qualitative)

Grad-CAM [10] on the final convolutional block for one ordinal and one cross-entropy checkpoint across eight KL1 test knees. In both models, activation concentrates on the joint space, along the tibial plateau and the medial and lateral joint margins, including on cases they misgrade. Ordinal maps are broader, spanning both compartments; cross-entropy maps are more focal.

This is qualitative. The release contains no joint-space segmentations, so there is no reference region against which to compute an overlap statistic. No test is reported. Eight cases drawn from one seed of each arm could look different under another sample, and cases were selected by the ordinal model's correctness, so the cross-entropy model's misgrading of all eight is consistent with its lower KL1 recall but is not evidence for it.

### 3.9 Two of our own findings did not survive further evidence

Both appear here rather than in limitations, because both are results.

**A withdrawn finding (F4).** From one seed per arm we reported that the released default matrix wm02 outperformed wm04 (accuracy +0.0242, patient-bootstrap interval excluding zero) and inferred that the distributed checkpoints, and by extension the published result, had most likely been trained with wm02. At three seeds per arm the paired difference is +0.0119 [−0.0148, +0.0386], p = 0.196, with MAE, MSE and QWK all null and MSE nominally favouring wm04. The per-seed differences shrink to +0.0242, +0.0072 and +0.0042, and one wm02 run ties one wm04 run. Agreement with the distributed checkpoint's individual predictions leans towards wm02 (80.8% ± 2.1 vs. 77.1% ± 1.5) but the arms overlap.

The finding is withdrawn. The error was that its interval covered test-set sampling and not training variance. Separating these matrices would require approximately 29 seeds per arm.

**A demoted primary outcome (amendment 3).** We pre-specified the under-call share as a co-primary confirmatory outcome on the strength of the two distributed checkpoints, in which cross-entropy under-called severity at 2.09:1 while the ordinal model was symmetric, at p = 1.6×10⁻¹⁵ (F2). Seed replication shows the quantity is unstable across training runs: the under-to-over ratio ranges from 1.02 to 2.55 within the ordinal arm alone and reverses direction between seeds, giving a paired-difference standard deviation of 0.2117 and requiring approximately 132 seeds. It is demoted to descriptive, and F2 is marked scope-limited: it describes those two released artefacts correctly and does not generalise.

The general error is worth stating because it is easy to repeat. An effect size taken from one run per arm cannot be used to power a seeded comparison, because the interval attached to it omits the dominant variance component.

---

## 4. Discussion

### 4.1 What this benchmark's reporting conventions permit

With σ = 0.0083 measured across nine runs (§3.4), a half-point improvement on this test fold is not distinguishable from the variability of the training procedure that produced it. Three papers report single numbers spanning 2.05 points, and none reports a repeated run.

The remedy is inexpensive relative to the experiments themselves: three to five seeds per configuration, a standard deviation beside every headline figure, and a statement of the effect size the design can resolve. Our own power analysis, recomputed with the measured σ, illustrates the asymmetry. Detecting the accuracy difference we observed between loss functions would require 20 seeds per arm; detecting the distant-error effect requires three.

This is not an accusation directed at any individual paper. It is an observation about what a reader can infer from a convention the entire subfield shares.

### 4.2 The ordinal loss works, and the paper measures it in the wrong units

Our clearest result is that the ordinal loss compresses error magnitude (§3.3). On accuracy the point estimate nominally favours cross-entropy and the comparison is underpowered by roughly sevenfold, so we cannot distinguish that difference from zero.

The paper's framing, an accuracy improvement, is the part we could not reproduce. It is also the part its own mechanism does not predict. A distance-weighted objective has no reason to convert incorrect answers into correct ones; it has every reason to move incorrect answers closer to the truth. Reported in MSE, quadratic-weighted kappa, or an adjacent-versus-distant error decomposition, the contribution is visible and defensible.

This distinction is not bookkeeping. The clinical difference between calling a KL4 knee KL3 and calling it KL2 is precisely what the ordinal loss improves and precisely what accuracy conceals. A grading aid that is wrong by one grade is a minor nuisance to a clinician reviewing the image; one that is wrong by three is a different category of failure.

### 4.3 KL1 as the unreported failure mode

Every model evaluated, the authors' included, recalls KL1 between 0.125 and 0.389, while the same models typically manage far higher recall on other grades (§3.6). The exception is instructive: in one run KL4, the rarest grade at 3.1% of the fold, is recalled marginally worse than KL1. Small-support grades are volatile and equally invisible in an aggregate.

KL1 is the earliest radiographic stage and the point at which conservative intervention has the most scope. It is also the grade whose definition is least stable across cohorts [14,15], so part of the failure is plausibly label noise that no model can be expected to overcome. How much is a question this study cannot answer: we did not re-read the radiographs, and the reliability literature we cite does not report agreement grade by grade. But a reader of the abstract cannot see any of this. An aggregate accuracy computed on a fold where 38.6% of images are KL0 is fully compatible with near-total failure on the clinically decisive grade.

A benchmark whose headline metric is least informative exactly where the clinical question is hardest will reward progress that does not transfer to the clinic.

### 4.4 On the release itself

The authors released code, data, and trained checkpoints, which exceeds what most papers in this area provide, and that openness is what made §3.1 findable at all. The specific gap — checkpoints that do not correspond to the published metrics, a test script referencing a file absent from the archive, and no record of which loss matrix trained what — is a bookkeeping failure of a kind any laboratory can make and that only a replication attempt surfaces.

We found no evidence of anything beyond that, and we state plainly that the published accuracy is reproducible to within approximately 2.4 points under the configuration the paper describes.

---

## 5. Limitations

**Three seeds per arm.** Adequate for the distant-error comparison, inadequate for MSE, accuracy, and the under-call share. Where a comparison is underpowered we say so rather than reporting a non-significant result as a null finding.

**One dataset, one partition, one architecture.** All results are VGG-19 on the authors' single released partition of an OAI-derived cohort. Target D was dropped, so we cannot speak to generalisation across architectures. The cohort's inclusion and exclusion criteria are not recoverable from the release, so we inherit their sample without being able to audit its construction.

**Apple MPS rather than CUDA.** Our runs are bitwise reproducible across restarts on this machine: the restarted wm02 seed reproduced its abandoned attempt's first seven epochs to 1×10⁻¹². MPS kernels are not numerically identical to CUDA, however, and this remains an untested contributor to the accuracy gap.

**Consumer hardware.** Approximately 2.5 hours per run bounded the design to nine runs. Observed epoch times varied between roughly 9 and 22 minutes depending on competing system load and thermal state. The machine hung twice during training, costing one abandoned run and one truncated at epoch 15 of 16; the truncated run's selected checkpoint was already the best of its 15 completed epochs. Both incidents are logged.

**No external validation.** MOST data is absent from the release (D9), so every result here is within-cohort. Nothing in this report speaks to whether these models transfer to another population or scanner, and nothing speaks to clinical utility.

**Stage 1 not reproduced.** The "fully automatic" claim is therefore only half-verified: we confirm that grading the detector's crops costs no accuracy (§3.5), not that the detector achieves its reported recall.

---

## 6. Reproducibility statement

**Repository.** https://github.com/Aunn-A/knee-oa-replication, tagged v1.0. Contains code, analysis plan with all amendments, discrepancy register, porting notes, every output table and figure, and each run's log, configuration, environment record, and per-image predictions. Model checkpoints (558 MB each) are not versioned; every script consuming them regenerates them. A fresh clone with no dataset rebuilds all eight prediction-derived tables byte-identically, verified against an actual fresh clone rather than the working tree.

**Original code.** Pinned as a git submodule at commit `dc19c2462111c3c5b27066e738fc11ddf57a6407`, never modified.

**Data.** Mendeley DOI 10.17632/56rmx5bjcr.1, file `KneeXrayData.zip`, 7,171,571,746 bytes, SHA-256 `3b4b93b3a3e2e2f059684f5d2b8bbd05aa7776d0199365fc6db51b93dc667505`, verified against the publisher's hash. The raw archive is read-only throughout.

**Environment.** Python 3.14.6, torch 2.14.0, torchvision 0.29.0, numpy 2.5.3, scikit-learn 1.9.1, scipy 1.18.1, Pillow 12.3.0, on Apple Silicon (MPS, no CUDA). Pinned in `requirements.txt` and recorded per run.

**Determinism.** Every run takes an explicit seed; the seeding module seeds Python, NumPy and torch, enables deterministic algorithms, and disables kernel autotuning. The original sets no seed and enables autotuning (D6).

**Tests.** 58, including the hand-computed ordinal-loss verification, the row-versus-column indexing check, and the fixed 5×5 confusion-matrix regression tests.

---

## Figures

Figures are generated from committed prediction files by `src/report/make_figures.py`. Specifications and captions follow.

**Figure 1. Measured training variance against published margins on this benchmark.**
Horizontal axis: test accuracy. Plot the nine individual run accuracies as points, coloured by arm (wm04, wm02, cross-entropy), with arm means and ±1 SD bars. Overlay three vertical reference lines at the published values 0.6969, 0.7023 and 0.7174, labelled. Annotate the 0.54-point Chen-to-DenseNet margin against the 0.83-point pooled σ.

*Caption:* Nine training runs of VGG-19 (three seeds each for two ordinal weight matrices and cross-entropy) against three single-number results published on the identical 1,656-image test fold. Pooled seed-to-seed standard deviation is 0.0083. The margin between the first two published entries (0.54 points) is smaller than one standard deviation of the training procedure. None of the three published results reports repeated runs or interval estimates. Our variance estimate derives from one architecture on one hardware platform and is not directly transferable to those studies.

**Figure 2. Error-distance distribution by loss function.**
Grouped bar chart. Horizontal axis: absolute grade distance of incorrect predictions (1, 2, 3, 4). Vertical axis: proportion of all errors. Two series (ordinal wm04, cross-entropy), each pooled across three seeds, with per-seed points overlaid to show consistency.

*Caption:* Distribution of error magnitude across three matched seeds per arm, n = 1,656 test images per run. The ordinal loss reduces errors of two grades or more from 24.1% to 13.1% of all errors (paired difference −0.1107, 95% CI −0.1794 to −0.0420, p = 0.020), while total error count is essentially unchanged. This is the only pre-specified outcome adequately powered at three seeds.

**Figure 3. Per-class recall across all eleven evaluated models.**
Dot plot, one row per KL grade, one point per model, with the two distributed checkpoints marked distinctly. Annotate class support (KL0 n=639, KL1 n=296, KL2 n=447, KL3 n=223, KL4 n=51).

*Caption:* Recall by KL grade for all eleven models evaluated, comprising nine runs from this study and the two checkpoints distributed with the original release. KL1 recall ranges from 0.125 to 0.389. KL4, with only 51 supporting cases, is volatile and in one run is recalled marginally below KL1. Aggregate accuracy on this fold is dominated by KL0, which comprises 38.6% of test images.

**Figure 4. Reliability diagrams before and after temperature scaling.**
Two panels. Left: raw reliability curves for one representative run per arm, with the diagonal. Right: the same after temperature scaling. Annotate ECE and fitted temperature for each.

*Caption:* Calibration of ordinal and cross-entropy models, n = 1,656. Raw expected calibration error does not differ between arms (0.0694 ± 0.0206 vs. 0.0643 ± 0.0217, p = 0.737). After temperature scaling fitted on validation data only, ordinal models retain more calibration error (0.0491 vs. 0.0317, p = 0.029). This comparison is unpaired, pools two ordinal configurations, and is a second test following a failed first test; it is reported as hypothesis-generating.

**Figure 5. Confusion matrices.**
Four panels, 5×5 heatmaps with counts: distributed ordinal checkpoint, distributed cross-entropy checkpoint, our wm04 seed 0, our cross-entropy seed 0. Common colour scale.

*Caption:* Confusion matrices on the 1,656-image test fold. Rows are reference KL grade, columns predicted. Mass concentrates on and adjacent to the diagonal in all four models; the KL1 row is diffuse in every case.

**Figure 6. Radiographic basis of KL grading with model attention on KL1 cases.**
Two panels. Left: a representative test-set radiograph annotated with the features KL grading reads — medial and lateral joint-space width, marginal osteophyte sites, subchondral sclerosis. Right: the existing Grad-CAM overlays for KL1 cases from one ordinal and one cross-entropy checkpoint.

*Caption:* Left: the radiographic features on which Kellgren–Lawrence grades are assigned, annotated on a test-fold image. Right: Grad-CAM attention for eight KL1 cases under one ordinal and one cross-entropy checkpoint. Attention concentrates on the joint space in both models, including on misgraded cases. Qualitative only: no joint-space segmentations exist in the release, so no region-overlap statistic can be computed, and cases were sampled by the ordinal model's correctness.

---

## References

1. Kellgren JH, Lawrence JS. Radiological assessment of osteo-arthrosis. *Annals of the Rheumatic Diseases.* 1957;16(4):494–502.
2. Tiulpin A, Thevenot J, Rahtu E, Lehenkari P, Saarakkala S. Automatic knee osteoarthritis diagnosis from plain radiographs: a deep learning-based approach. *Scientific Reports.* 2018;8:1727. doi:10.1038/s41598-018-20132-7
3. Chen P, Gao L, Shi X, Allen K, Yang L. Fully automatic knee osteoarthritis severity grading using deep neural networks with a novel ordinal loss. *Computerized Medical Imaging and Graphics.* 2019;75:84–92. doi:10.1016/j.compmedimag.2019.06.002
4. Redmon J, Farhadi A. YOLO9000: better, faster, stronger. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition.* 2017:7263–7271.
5. Simonyan K, Zisserman A. Very deep convolutional networks for large-scale image recognition. *arXiv:1409.1556.* 2014.
6. Deng J, Dong W, Socher R, Li LJ, Li K, Fei-Fei L. ImageNet: a large-scale hierarchical image database. *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition.* 2009:248–255.
7. Chen P. Knee osteoarthritis severity grading dataset. *Mendeley Data*, V1. 2018. doi:10.17632/56rmx5bjcr.1
8. Jain RK, Sharma PK, Gaj S, Sur A, Ghosh P. Knee osteoarthritis severity prediction using an attentive multi-scale deep convolutional neural network. *Multimedia Tools and Applications.* 2024;83:6925–6942. doi:10.1007/s11042-023-15484-w (preprint arXiv:2106.14292, 2021).
9. Guo C, Pleiss G, Sun Y, Weinberger KQ. On calibration of modern neural networks. *Proceedings of the 34th International Conference on Machine Learning.* 2017:1321–1330.
10. Selvaraju RR, Cogswell M, Das A, Vedantam R, Parikh D, Batra D. Grad-CAM: visual explanations from deep networks via gradient-based localization. *Proceedings of the IEEE International Conference on Computer Vision.* 2017:618–626.
11. Cohen J. Weighted kappa: nominal scale agreement with provision for scaled disagreement or partial credit. *Psychological Bulletin.* 1968;70(4):213–220.
12. Clopper CJ, Pearson ES. The use of confidence limits illustrated in the case of the binomial. *Biometrika.* 1934;26(4):404–413.
13. Osteoarthritis Initiative. National Institute of Arthritis and Musculoskeletal and Skin Diseases. https://nda.nih.gov/oai
14. Schiphof D, Boers M, Bierma-Zeinstra SMA. Differences in descriptions of Kellgren and Lawrence grades of knee osteoarthritis. *Annals of the Rheumatic Diseases.* 2008;67(7):1034–1036. doi:10.1136/ard.2007.079020
15. Gonçalves FB, Rocha FA, Albuquerque RP, Mozella AP, Crespo B, Cobra H. Reproducibility assessment of different descriptions of the Kellgren and Lawrence classification for osteoarthritis of the knee. *Revista Brasileira de Ortopedia.* 2016;51(6):687–691. doi:10.1016/j.rboe.2016.10.009
16. Yong CW, Teo K, et al. Knee osteoarthritis severity classification with ordinal regression module. *Multimedia Tools and Applications.* 2022;81:41497–41509. doi:10.1007/s11042-021-10557-0

**Note on references.** Entry 8 has been verified: the preprint was published as Jain RK, Sharma PK, Gaj S, Sur A, Ghosh P, *Multimedia Tools and Applications* 2024;83:6925–6942, and the reference now gives the journal version.

Two previously uncited claims have been resolved as follows.

*KL1 reliability.* The earlier statement that KL1 has the lowest inter-reader agreement of the five grades **could not be sourced** to a primary study reporting agreement grade by grade; the reliability literature we located reports overall weighted kappa, or agreement at the KL0/KL1/KL2 boundary, not per-grade figures. **The claim has been weakened** in §1.1, §3.6 and §4.3 to what references [14] and [15] support: the wording of the KL grades differs between the cohorts that use the scale, reproducibility across those wordings is poor, and disagreement concentrates where the criteria turn on "doubtful" versus "definite". The manuscript now states explicitly that we cannot quantify how much of the KL1 failure is label noise.

*The 70.23% DenseNet-161 result.* The primary paper is now cited as [16] (Yong et al., *Multimedia Tools and Applications* 2022;81:41497–41509). **The figure itself is still attributed to the OsteoHRNet comparison table [8], not confirmed against the primary text**, whose full text we could not obtain; secondary reporting of a published accuracy for a fold the citing paper did not run is exactly the kind of provenance gap this replication documents elsewhere (F1). Two further checks remain open for a submitting author with journal access: confirming that [16] reports 70.23% for this test fold, and confirming its full author list, which we could not retrieve beyond the first two authors.

---

## Appendix A — Discrepancy register

`DISCREPANCY_LOG.md` is attached in full. Summary follows.

| ID | Subject | Status |
|---|---|---|
| D1 | Repository named in the paper vs. live repository | Redirect verified; paper text not obtained |
| D2 | Released default wm02 vs. credited wm04 | Open; not separable at three seeds (F4) |
| D3 | Shell script 16/24 vs. argparse defaults 12/32 | Recorded; shell script followed |
| D4 | 0.344 reported as MAE, written by an MSE code path | Resolved; neither, for the distributed model (F1) |
| D5 | `ordinal_mse(poly_num=1)` returns MAE | Recorded |
| D6 | No seed in the original training script | Resolved; σ measured (F5) |
| D7 | Test set scored during the original's training | Recorded; our loop never touches it |
| D8 | Split stratified on the right knee only | Resolved by split audit |
| D9 | MOST hooks present, no MOST data | Resolved; 0 of 23,832 entries |
| D10 | Released code does not run on a modern stack | Verified by execution; ported |
| D11 | Checkpoints under `model_best/`, `wm04` path absent | Open; matrix not recoverable |
| D12 | `auto_test` naming; 96 crops of unknown side | Recorded |
| D13 | `auto_test` coverage 92.15% vs. reported recall 92.2% | Recorded; corroborating inference only |

| ID | Finding | Strength |
|---|---|---|
| F1 | Distributed checkpoints ≠ published results | Decisive (integer arithmetic) |
| F7 | Ordinal loss reduces distant errors 24.1% → 13.1% | p = 0.020, powered at three seeds |
| F5 | σ = 0.0083 exceeds published margins | Direct measurement, nine runs |
| F6 | Automatic crops cost coverage, not accuracy | Matched design, four models |
| F3 | KL1 recall 0.125–0.389 across eleven models | Direct, exact intervals |
| F8 | Calibration gap appears only after temperature scaling | Suggestive, p = 0.029 |
| F9 | Grad-CAM attends to joint space on KL1 | Qualitative only |
| F2 | Directional bias of the two distributed checkpoints | **Scope-limited** |
| F4 | wm02 vs. wm04 | **Withdrawn** |
