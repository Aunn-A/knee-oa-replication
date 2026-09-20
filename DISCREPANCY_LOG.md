# Discrepancy Log

Running register of discrepancies; appendix of the final report. See REPLICATION_PLAN.md section 8.

All `[CODE]` line references are to `external/GradingKneeOA` at pinned commit
`dc19c2462111c3c5b27066e738fc11ddf57a6407` (see PORTING_NOTES.md), re-checked on 2026-09-16.

**Evidence tiers** (REPLICATION_PLAN.md section 0): `[ABS]` indexed abstract · `[CODE]` authors' released source ·
`[DATA]` Mendeley dataset record · `[3P]` third-party peer-reviewed papers · `[INF]` inference · `[GAP]` could not obtain.

**Status values:** *Verified* = seen directly in the pinned source or live resource; *Open* = needs an experiment or source not yet obtained;
*Resolved* = settled by our own results (with table/figure reference); *Recorded* = factual, nothing to resolve, reported as-is.

| # | Item | Evidence tier | Source | Status |
|---|---|---|---|---|
| D1 | Repo named in the paper (`KneeAnalysis`) differs from the live repo (`GradingKneeOA`). | `[INF]` for the paper's wording; live check for the rename | Paper wording: REPLICATION_PLAN.md header note; article body not obtained `[GAP]`. Rename: `https://github.com/PingjunChen/KneeAnalysis` returns HTTP 301 → `PingjunChen/GradingKneeOA` (checked 2026-09-16). Repo `README.md` does not mention either name. | Verified (redirect); Open (exact URL printed in the paper — confirm if full text is obtained) |
| D2 | Released default loss matrix (wm02) ≠ matrix behind the published result (wm04). | `[CODE]`; `[DATA]` for archive contents | `ClsKL/utils/loss_util.py:20-24` (wm02 uncommented, active); `:34-38` (wm04 commented out). `ClsKL/test/test_kl.sh:6-7` loads `models/model_matrix/wm04/0.697-0.344.pth`. That path is **not in the Mendeley archive**: there is no `model_matrix/` or `wm01`–`wm04` directory, and the 13 shipped `wloss=1` checkpoints under `models/model_best/` do not record which matrix was used (D11; `outputs/tables/T0_shipped_checkpoints.csv`). The wm04 attribution therefore rests on `test_kl.sh` alone. **Tested directly at 3 seeds per arm (F4):** wm02 and wm04 are statistically indistinguishable — accuracy difference +0.0119 [−0.0148, +0.0386], p = 0.196; MAE, MSE and QWK all null. Prediction agreement with the shipped `wloss=1` checkpoint leans wm02 (80.8% ± 2.1 vs 77.1% ± 1.5) but the arms overlap. | Verified (code); Open. Target C at 3 seeds per arm cannot separate the matrices (F4): both reproduce the published accuracy range and neither is shown to be the one behind the release. Resolving it would need about 29 seeds per arm at the measured sigma 0.0066. |
| D3 | `train_kl.sh` (16 epochs, batch 24) ≠ argparse defaults (12 epochs, batch 32). | `[CODE]` | `ClsKL/train/train_kl.py:25` (`--num_epoch` default 12), `:26` (`--batch_size` default 32); `ClsKL/train/train_kl.sh:3` (`--batch_size 24`), `:7` (`--num_epoch 16`). | Verified; Recorded (we follow `train_kl.sh`: 16 epochs, batch 24) |
| D4 | `0.344` is called MAE in the abstract but written by an MSE code path in the checkpoint filename. *(Original wording; the "MSE code path" part is unsupported, see Source.)* | `[ABS]` for "MAE 0.344"; `[CODE]` for the filename formats; `[DATA]` for the shipped checkpoint evaluated by us | **Evaluation of the shipped `vgg19/vgg-19-SGD-1/9-0.677-0.696-0.475.pth`** on the 1,656 test images (`outputs/tables/T1_shipped_vgg19_eval.csv`, `outputs/runs/shipped_vgg19_wloss1/predictions_test.csv`). It reproduces its own filename: val accuracy 0.6768 (file 0.677), test accuracy 1153/1656 = 0.6963 (file 0.696), test MSE 786/1656 = 0.4746 (file 0.475). So the ported pipeline reproduces the authors' evaluation of this checkpoint. Its test MAE is 596/1656 = **0.3599** (95% CI 0.331 to 0.391); error sizes are 412 at |d|=1, 89 at |d|=2, 2 at |d|=3, 0 at |d|=4. **Three possibilities, tested on integers.** The paper's 0.344 needs a total of 569 or 570 over 1,656 images (the only integers that round to 0.344), and its accuracy 0.697 (69.69% `[3P]`) needs 1,154 correct. (i) *0.344 is this checkpoint's MAE*: no. Its total |d| is 596, 26–27 too high. (ii) *0.344 is this checkpoint's MSE*: no. Its total d² is 786, 216–217 too high. (iii) *Neither, so the paper's model is not this checkpoint*: supported. Could re-running the same model shift a few predictions enough? Keeping accuracy within 1 image while cutting total |d| by 26 needs at least 23 changed predictions. Each available change (2→1, 3→2, 3→1, 3→0) lowers d² by at least 3 per unit of |d| removed, so MSE would fall to ≤ (786 − 78)/1656 = 0.428. That contradicts the 0.475 the authors themselves recorded for this checkpoint. The 95% CI containing 0.344 does not change this: it describes sampling of patients, while identity on these fixed 1,656 images is exact. The one-image accuracy difference (1,153 vs 1,154) is also consistent with a different model. **What 0.344 is for the paper's model** cannot be observed from shipped files (`test_kl.sh`'s `wm04/0.697-0.344.pth` is not in the archive, D11). The MAE reading is supported, not established: the abstract calls it MAE `[ABS]`, and `test_kl.sh` → `test_kl.py:44` → `eval_model` prints exactly two numbers, `Acc` and `ABE` with `poly_num=1` (`eval_eng.py:136`), matching the two-number filename `0.697-0.344` `[INF]`. An MSE of 0.344 at 69.7% accuracy is arithmetically possible (minimum 0.303), so the MSE reading is not ruled out by arithmetic alone. The earlier "MSE code path" inference is unsupported: `0.697-0.344.pth` has 2 numbers where `train_eng.py:80-83` writes 4. | Resolved (case iii): 0.344 is neither the MAE (0.360) nor the MSE (0.475) of the shipped VGG-19 `wloss=1` checkpoint, so the published model is not this shipped checkpoint. Residual, not resolvable from released files: that 0.344 is an MAE for the unreleased model (supported `[ABS]` + `[INF]`). |
| D5 | Function `ordinal_mse` returns MAE when `poly_num=1`. | `[CODE]` | `ClsKL/utils/eval_util.py:11` (weight `\|i-j\|^poly_num`), `:16` (default `poly_num=2`), `:21` (sum of weighted confusion matrix / n). | Verified; Recorded (naming trap, noted in CLAUDE.md) |
| D6 | No seed in the original training script — original result carries unquantified variance. | `[CODE]` | `ClsKL/train/train_kl.py:1-63`: no `torch`/`numpy`/`random` seed set; `:45` sets `cudnn.benchmark = True` (further non-determinism). No `seed` anywhere under `ClsKL/`; the only seeds in the repo are in `DetJoint/` (`preprocess/split_train_val_test.py:73`, `preprocess/save_det_h5.py:106`, `train/train_knee.py:44`). | Verified; **Resolved for this pipeline**: seed-to-seed SD of test accuracy measured for the first time over 6 runs (3 seeds x 2 matrices, identical configs otherwise): wm04 0.0081, wm02 0.0046, pooled sigma **0.0066** (MAE SD 0.0194 / 0.0122, MSE 0.0435 / 0.0293, QWK 0.0118 / 0.0097). **Updated after Target B:** with the cross-entropy arm added (SD 0.0110), the figure pooled over all three arms, nine runs, is **sigma = 0.0083**; the 0.0066 above pools the two ordinal arms only. The report uses 0.0083 for statements about the pipeline in general (replication_report.md section 3.4). The original's single unseeded number therefore carries roughly +/-0.007 accuracy of run-to-run variance (`outputs/tables/T1_target_wm0*_eval_seed*.csv`, F4 table). Open only for whether 5 seeds tighten this estimate. |
| D7 | Training-time checkpointing evaluated the test set repeatedly (not selection leakage, but worth recording). | `[CODE]` | `ClsKL/utils/train_eng.py:77-85`: whenever `val` accuracy `>=` best so far (ties included), `eval_test(..., "test")` runs and the test score is written into the checkpoint filename. Selection itself uses validation accuracy only. | Verified; Recorded (our pipeline evaluates test once per frozen config) |
| D8 | Split stratified on the right knee only. | `[CODE]`; `[INF]` that the shipped `kneeKL224` folds inherit this split | `DetJoint/preprocess/split_train_val_test.py:26-29` (skips keys ending `L`, bins patient by `R` grade); `:32` shuffle within bin; `:48-57` 70/10/20 slices; `:62-67` both knees copied to the same fold; `:73` `np.random.seed(1234)`. | Resolved. In the released `kneeKL224` folds, per-grade right-knee patient counts in train/val/test exactly match the code's 70/10/20 `int()` slicing for all 5 grades; no patient, knee or byte-identical image appears in more than one fold; both knees of every patient share a fold (`outputs/tables/T0_split_checks.csv`, `T0_split_audit.csv`; `src/data/verify_splits.py`). |
| D9 | MOST external-validation transforms present in the loader; no MOST data released. | `[CODE]`; `[DATA]` for absence of MOST (archive listing) | `ClsKL/utils/loader.py:32-39` defines `most_test` / `most_auto_test` transforms, but `:12` `phases` excludes them. `DetJoint/yolo_v2/datasets/knee.py:15` accepts mode `"most"`. **Archive check (2026-09-18):** 0 of 23,832 entries in `KneeXrayData.zip` contain "most" in any case. The top-level folders are `ClsKLData/{kneeKL224,kneeKL299,models}` and `DetKneeData/{H5,best_models,results}` (`results/` is an empty folder). The port keeps the unused transforms unchanged (`src/data/loader.py:38-45`). | Resolved. No MOST data in the release; the MOST hooks are dead code. External validation on MOST is not replicable from the release (REPLICATION_PLAN §2). |
| D10 | Released code targets Python 2 / PyTorch ~0.4 and does not execute on a modern stack (see REPLICATION_PLAN.md §3). | `[CODE]`; executed on Python 3.14.6 / torch 2.14.0 / torchvision 0.29.0 / NumPy 2.5.3; `[INF]` for the exact original versions | **Unmodified authors' modules, imported in place (2026-09-18):** `utils.train_eng` → `ModuleNotFoundError: No module named 'torch_util'` (Python 2 implicit relative import, `train_eng.py:10`); `utils.eval_eng` → `ModuleNotFoundError: No module named 'deepdish'` (`eval_eng.py:8`); `utils.loss_util`, `utils.model`, `utils.loader` import; calling `weighted_loss` → `AttributeError: module 'numpy' has no attribute 'float'` (`loss_util.py:24`). So training (`train_kl.py` → `train_eng`) and evaluation (`test_kl.py` → `eval_eng`) cannot start unmodified. Other breakages found by reading: `train_eng.py:7,52` `Variable`; `:71-72` `.cpu().tolist()`; `:84` whole-module pickle; `loss_util.py:52` `.cuda()`; `model.py:31` `pretrained=`. **Port:** PORTING_NOTES P1–P23 fix only these (plus seeding/determinism). 58 tests pass. The port evaluates the authors' shipped VGG-19 checkpoints end to end and reproduces their filename metrics at 3 dp (wloss=1: val 0.677, test 0.696, MSE 0.475; wloss=0: test 0.693, MSE 0.497), which is evidence the evaluation path is faithful. The training loop is ported and tested only on synthetic data with a stand-in model. | Verified (executed): released code does not run unmodified. Resolved for evaluation: the port reproduces the authors' own checkpoint metrics. Open for training: not yet run on real data (Target A smoke run). |
| D11 | The archive ships classification checkpoints under `models/model_best/`, while `test_kl.sh` references `models/model_matrix/wm04/0.697-0.344.pth`, which is absent. The training script's default output directory, `models/cmpLoss` (`train_kl.py:29`), is also absent. | `[DATA]` archive listing; `[CODE]` naming scheme | `outputs/tables/T0_shipped_checkpoints.csv` (from `src/data/audit_checkpoints.py`, zip central directory only, no `.pth` opened). 26 ClsKL checkpoints = 13 architectures × trailing digit {0,1}, paths `model_best/<arch>/<net>-<depth>-SGD-<d>/<epoch>-<val_acc>-<test_acc>-<test_mse>.pth`, decoded with `ClsKL/train/train_kl.py:47` (`{net_type}-{depth}-{optim}-{wloss}`) and `ClsKL/utils/train_eng.py:80-83`. No file is named `0.697-0.344`; the nearest is `vgg19/vgg-19-SGD-1/9-0.677-0.696-0.475.pth` (test acc 0.696, test MSE 0.475). Shipped paths depart from what `train_eng.py` writes: no `<session>` directory (`:17`) in 26/26, an extra per-architecture grouping directory in 26/26, and single-digit epochs not zero-padded (`:80` `zfill(2)`) in 21/26, so the files were renamed or reorganised after training, or written by a different code version `[INF]`. The trailing digit is `wloss`: `train_eng.py:17` joins `session` as a separate path level after `best_model_name`, `best_model_name` is the 4-part `{net_type}-{depth}-{optim}-{wloss}` (`train_kl.py:47`), every shipped folder matches that pattern, and every architecture has exactly one `-0` and one `-1` folder. `wloss=1` names do not record the weight matrix. **Evaluated since (2026-09-17):** both VGG-19 checkpoints, `vgg-19-SGD-1` and `vgg-19-SGD-0`, reproduce their filename accuracy and MSE at 3 dp on the test fold (`T1_shipped_vgg19_eval*.csv`), which confirms the filename fields decode as documented. The VGG-19 `wloss=1` checkpoint is not the published 0.697 / 0.344 model (D4, key finding F1). The other 12 architecture pairs have not been evaluated. None is the non-BN VGG-19 of the published configuration (`train_kl.sh --depth 19`); the nearest, `vgg-19bn-SGD-1`, is the batch-norm variant (filename test accuracy 0.683). So none can be the published headline model unless the paper's architecture differs from `train_kl.sh`. The weight matrix is not stored in any checkpoint and the loss is not part of the saved module, so it cannot be read off directly. **Behavioural inference attempted and inconclusive (F4, 3 seeds per arm):** agreement with the shipped `wloss=1` checkpoint's predictions is 80.8% ± 2.1 for wm02 against 77.1% ± 1.5 for wm04, with the arms overlapping (best wm04 78.0%, worst wm02 78.7%), and the accuracy difference is not significant (p = 0.196). Two further `.pth` under `DetKneeData/best_models/` are detection checkpoints and are not decoded. | Verified (archive listing; VGG-19 pair evaluated). Answered: no released checkpoint is the published VGG-19 0.697 / 0.344 model (D4, F1). Open: which weight matrix trained the `wloss=1` checkpoints — not recoverable from the files, and behavioural inference at 3 seeds per arm is inconclusive (F4). |
| D12 | `auto_test` names knees `<patient_id>_1.png` / `_2.png` instead of the `L`/`R` used in train/val/test, and holds 1,526 of the 1,656 test knees. The digit is detection order, not side. | `[DATA]` file list; `[INF]` for the side mapping | `data/processed/manifests/auto_test.csv` (`src/data/build_manifests.py`). All 811 auto_test patients are test patients; none are in train or val. **Patients with both crops (715):** `_1`→R, `_2`→L. For the 330 whose L and R grades differ, `_1` has the R grade and `_2` the L grade in 330/330 (reverse 0/330). This fits the radiographic convention (the patient's right knee is on the image's left, so the first knee detected left to right is the right). **Patients with only `_1` (96):** the side is not recoverable from the name. `_1` matches the R grade in 26, the L grade in 21, and 49 have equal L/R grades, so a lone crop is whichever knee was detected. These 96 crops have laterality `unknown` in the manifest and are not inferred from grades. No patient has `_2` only. The authors state no mapping. The 130 missing knees are 17 test patients with no auto_test crop (34 knees) plus one knee from each of the 96 single-crop patients (side unknown). Every unknown-side crop carries the grade of one of that patient's test knees, and no auto_test image is byte-identical to any test, train or val image (`T0_split_checks.csv`). | Verified (file list and grade agreement); Recorded (mapping used for two-crop patients only; 96 crops `unknown`). Target E must report auto_test results on these 1,526 knees, not 1,656; any by-side analysis of auto_test must exclude or separately report the 96 unknown-side crops |
| D13 | `auto_test` knee coverage is close to the paper's detection recall (R2: 92.2% at JI ≥ 0.75), which is corroborating evidence that `auto_test` holds the knees the detector localised successfully. | `[DATA]` counts; `[ABS]` for 92.2%; `[INF]` for the link | **Arithmetic:** 1,526 / 1,656 = 0.921498 = 92.1498%. That is 92.15% to 2 dp but **92.1% to the paper's 1 dp**, so it does not round to 92.2%: that needs ≥ 1,527 knees (≥ 92.15%). The gap is one knee (0.06 percentage points). **Same patients:** `DetKneeData/H5/testH5` has 828 radiographs whose IDs are identical to the 828 `kneeKL224` test patients (train 2,889 and val 413 also identical; filenames only, no `.h5` opened). **Not established:** (a) that auto_test was filtered at exactly JI ≥ 0.75 (no filtering code or threshold ships with the grading data; `DetJoint/eval/model_eval.py` uses `JIthresh = 0.75` for evaluation only); (b) that the paper's 92.2% was computed on this same test fold, or on the same detector checkpoint as produced auto_test (two detector checkpoints ship: `best_models/1` and `best_models/1wd`). The one-knee difference is itself unexplained. **Failure structure:** the 130 missing knees are 17 patients with both knees missing and 96 with one missing. If the 130 losses fell independently at random across the 1,656 knees, the expected number of patients losing both is 5.07 (exact conditional distribution), and P(≥ 17) = 1.9 × 10⁻⁶. So losses are clustered by patient, which suggests whole-radiograph causes (e.g. image quality, positioning, or a detector failure on the whole image) rather than independent per-knee misses `[INF]`. | Recorded (corroborating `[INF]` for R2, not a replication of R2; Stage 1 detection is out of scope) |

## Key finding F1: the released checkpoints do not correspond to the published results

Detail and arithmetic in **D4**; related **D2** (wm02 vs wm04) and **D11** (the absent `models/model_matrix/wm04` path).

- The paper reports VGG-19 with the ordinal loss at accuracy 0.697 and MAE 0.344 `[ABS]`. `test_kl.sh` points to
  `models/model_matrix/wm04/0.697-0.344.pth`, and that file is not in the Mendeley release (D11).
- The release's VGG-19 ordinal-loss checkpoint, `models/model_best/vgg19/vgg-19-SGD-1/9-0.677-0.696-0.475.pth`, evaluated with
  the ported pipeline on the 1,656 test images, reproduces its own filename exactly at 3 dp: val accuracy 0.677, test accuracy 1153/1656 = 0.696,
  test MSE 786/1656 = 0.475. Its test MAE is 596/1656 = **0.3599** (95% CI 0.331 to 0.391).
- The paper's 0.344 needs a total error of 569–570 over 1,656 images. This checkpoint's totals are 596 (absolute) and 786 (squared), so 0.344 is
  neither its MAE nor its MSE. The gap cannot be explained by a few changed predictions without contradicting the checkpoint's own recorded MSE (D4).
- **Conclusion:** the released checkpoint is not the model behind the published 0.697 / 0.344. The weight matrix used for the released `wloss=1`
  models is not recorded (D11), and no released file carries the wm04 attribution (D2). **The published numbers therefore cannot be verified from
  the release.** This says nothing about whether they are correct. Retraining (Target A) tests whether they are reproducible.
- Evidence: `outputs/tables/T1_shipped_vgg19_eval.csv`, `outputs/runs/shipped_vgg19_wloss1/predictions_test.csv`,
  `outputs/runs/shipped_vgg19_wloss1/checkpoint_provenance.json`.

## Key finding F2 (SCOPE-LIMITED to the two shipped checkpoints — does not generalise across training runs)

**Scope limit added 2026-09-21, after seed replication (F7).** The finding below is correct for the two shipped checkpoints, and it is not
retracted: on those two models the directional difference is large and the exact binomial test is decisive. But it **does not generalise across
training runs.** Our own 6 runs (3 seeds per arm) give an under-call share of 0.5830 ± 0.1174 for the ordinal loss and 0.6352 ± 0.1072 for
cross-entropy, a paired difference of −0.0521 [−0.5781, +0.4738], p = 0.711. The per-run under:over ratios swing from 1.02 to 2.55 within the
ordinal arm and 1.20 to 3.07 within the CE arm — the direction reverses between seeds of the same configuration. The SD of the paired differences
is 0.2117, so detecting an effect of this size would need about 132 seeds per arm. **Two single checkpoints cannot establish a directional property
of a loss function.** Treat F2 as a description of those two artefacts, not as a general claim about ordinal versus cross-entropy training.

Evidence: `outputs/tables/T2_directional_bias.csv` (`src/eval/error_structure.py`), from the two shipped VGG-19 checkpoints'
test predictions. `[DATA]` observed; `[INF]` for the mechanism.

| | errors | over-calls (pred > true) | under-calls (pred < true) | under:over | mean signed error | exact binomial, symmetry |
|---|---|---|---|---|---|---|
| wloss=0 (cross-entropy) | 509 | 165 | 344 | **2.09** [1.71, 2.55] | −0.130 [−0.166, −0.093] | p = 1.6 × 10⁻¹⁵ |
| wloss=1 (ordinal) | 503 | 256 | 247 | **0.97** [0.80, 1.18] | +0.007 [−0.030, +0.045] | p = 0.72 |
| paired difference | −6 [−43, +30] | +91 [+65, +118] | −97 [−123, −73] | −1.12 [−1.49, −0.85] | +0.137 [+0.110, +0.165] | — |

- Cross-entropy errors are strongly asymmetric: 67.6% of its directional errors under-call severity (95% Clopper-Pearson 63.3–71.6%), which the exact
  binomial test rejects as symmetric. The ordinal model's errors are indistinguishable from symmetric: 49.1% under-calls (44.4–54.1%), p = 0.72.
- The paired difference in the under-call share is −0.185 [−0.224, −0.147], and every directional CI excludes zero. Unlike the adjacent/distant
  split and accuracy, **this difference is clearly larger than patient-sampling noise** — while overall error counts barely move (509 vs 503),
  about 95 errors change direction.
- **Two competing explanations; Target C is the discriminating experiment.**
  - *(a) wm04 asymmetry — now CONTRADICTED by direct test.* wm04 is the only asymmetric matrix, and only on the KL0/KL1 pair: raw `W[0][1] = 3`
    vs `W[1][0] = 4` (adjusted 4 vs 5, `loss_util.py:34-35`). Under-calling a KL1 knee costs more than over-calling it, so (a) predicts wm04
    should push errors toward over-calling. **Our seed-0 runs show the opposite:** wm04 under-called at 2.55:1 (400 under, 157 over,
    p = 1.9 × 10⁻²⁵ against symmetry) while the fully symmetric wm02 was symmetric at 1.09:1 (p = 0.33) — F4,
    `outputs/tables/T2_targetC_directional_seed0.csv`. On one seed per arm this is not conclusive, but the direction is contrary to (a), so (a)
    is contradicted rather than merely unsupported. **This attribution was mine, offered when writing F2, and it was wrong**: the asymmetry it
    rests on is confined to one cell of one matrix, and the effect it predicts does not appear.
  - *(b) Majority-class drift, no asymmetry needed.* Cross-entropy is pulled toward the majority grade (KL0 is 38.6% of the test fold, 639/1,656),
    so its errors run downward. Any distance-weighted loss penalises probability mass on distant grades and pulls predictions inward, which would
    reduce under-calling even with a perfectly symmetric matrix.
  - The two cannot be separated from the released files: wm01, wm02 and wm03 are fully symmetric, and the matrix behind the shipped `wloss=1`
    checkpoint is not recorded (D11). **Target C** (wm01–wm04, one architecture, matched seeds, pre-specified in ANALYSIS_PLAN.md amendment 1)
    settles it: if the symmetric matrices shift the under-call share by a similar amount, (b) suffices; if only wm04 shifts it, (a) is supported.
    Explanation (b) remains consistent with everything observed: both shipped `wloss=1` and our wm02 run are near-symmetric, while cross-entropy
    under-calls. Until Target C completes with 3 seeds per arm the mechanism is `[INF]`, and F2 stands as an observation about the two shipped
    checkpoints.
- **The paper reports no directional analysis** — only accuracy, MAE and per-architecture comparisons `[ABS]`. Direction is invisible in those
  aggregates: both models here have nearly identical error counts.

## Key finding F3: both models miss most genuinely KL1 knees

Evidence: `outputs/tables/T2_per_class_recall.csv` (`src/eval/error_structure.py`); 95% Clopper-Pearson intervals. `[DATA]`

| KL grade | support | recall, wloss=1 (ordinal) | recall, wloss=0 (cross-entropy) |
|---|---|---|---|
| 0 | 639 | 0.870 [0.842, 0.895] | 0.905 [0.879, 0.926] |
| **1** | **296** | **0.176 [0.134, 0.224]** | **0.213 [0.168, 0.264]** |
| 2 | 447 | 0.749 [0.707, 0.789] | 0.667 [0.621, 0.710] |
| 3 | 223 | 0.749 [0.687, 0.804] | 0.758 [0.696, 0.813] |
| 4 | 51 | 0.843 [0.714, 0.930] | 0.765 [0.625, 0.872] |

- KL1 recall is 17.6% (ordinal) and 21.3% (cross-entropy): **about four in five genuinely KL1 knees are graded as something else**, and the
  intervals exclude any value above 27%. The misses split both ways: of 296 KL1 knees the ordinal model calls 131 KL0 and 108 KL2; cross-entropy
  calls 158 KL0 and 72 KL2. Every other grade is recalled at 67% or better.
- KL1 is 17.9% of the test fold, so ~80% failure on it costs only about 14 accuracy points, and a model can post 69.7% overall while being close to
  useless at this grade. The published result reports aggregate accuracy and MAE `[ABS]`, so this is not visible in it.
- Clinical reading, stated carefully: KL1 ("doubtful") is the earliest radiographic stage, where intervention has most scope, and it is also the
  grade with the lowest inter-reader agreement among human readers, so part of this failure may be label noise rather than model failure. Our own
  Target A runs must report per-class recall alongside accuracy. This is a comment on what the metric hides, not evidence about clinical utility,
  which this project does not test.

## Key finding F9 (Grad-CAM, qualitative): both losses attend to the joint space on KL1 cases, including when they misgrade them

Evidence: `outputs/figures/F4_gradcam_kl1.png` (`src/eval/gradcam.py`). Grad-CAM on `features[35]`, the ReLU after VGG-19's last convolution
(14×14 map), for one ordinal (wm04 seed 1) and one cross-entropy (seed 0) checkpoint, on 8 KL1 test knees sampled with a fixed seed: 4 the ordinal
model graded correctly and 4 it misgraded. `[DATA]` for the maps; the reading below is qualitative.

- In both models the activation sits **on the joint space** — along the tibial plateau and the medial and lateral joint margins — which is where
  KL1's doubtful narrowing and possible osteophytes would be read. Neither model is attending to borders, corners or obvious artefacts.
- The **ordinal** maps are broader, often covering both compartments and extending onto the femoral condyles; the **cross-entropy** maps are more
  focal, typically one bright region on a single compartment margin.
- On the **misgraded** cases both models still activate on the joint line. The failures do not look like attention landing somewhere irrelevant;
  they look like the same region being read differently.
- The 8 cases were chosen by the ordinal model's correctness, so the "correctly graded" label applies to the top row only. The cross-entropy model
  misgraded all 8, which is consistent with its lower KL1 recall (F3) but is not evidence for it, since the sample was not drawn to test that.

**This is qualitative and nothing here is measured.** There are no joint-space segmentations in the release, so there is no region to compute an
overlap against, and no statistic is reported or tested. Eight cases from one seed of each arm; a different sample could look different. It is
offered as illustration of where the networks look, not as evidence about why KL1 fails. Quantifying it would need joint-space annotations that the
dataset does not provide.

## Key finding F8 (calibration): the ordinal loss is not a proper scoring rule, and its probabilities behave accordingly — but only after temperature scaling is the difference visible

Evidence: `outputs/tables/T3_calibration.csv`, `outputs/figures/F3_reliability.png` (`src/eval/calibration.py`). 11 models: our 9 runs plus the two
shipped checkpoints. Temperature fitted on the **validation fold only**, never on test. `[DATA]`; `[INF]` for the mechanism.

**Prediction, stated before the numbers.** The authors' loss is `sum_i sum_j (p_ij * w_ij)^2 / B` (`loss_util.py:54`): softmax probabilities times
distance weights, squared and summed, with no log term and no term rewarding the mass placed on the true class. It is **not a proper scoring rule**
— its minimiser is not the true conditional distribution — so its softmax outputs have no reason to behave like probabilities. Cross-entropy is
proper. The prediction was that the ordinal models would be worse calibrated, and that fitting one temperature would narrow the gap.

| family | n | ECE (raw) | ECE after temperature scaling | fitted T |
|---|---|---|---|---|
| ordinal wm04 | 3 | 0.0765 ± 0.0299 | 0.0480 | 0.99 |
| ordinal wm02 | 3 | 0.0623 ± 0.0047 | 0.0503 | 0.91 |
| cross-entropy (ours) | 3 | 0.0643 ± 0.0217 | 0.0317 | 1.28 |
| shipped wloss=1 / wloss=0 | 1 / 1 | 0.0582 / 0.0302 | 0.0594 / 0.0234 | 1.06 / 1.17 |

**Raw ECE does not separate the arms.** Ordinal (6 runs) 0.0694 ± 0.0206 vs cross-entropy (3 runs) 0.0643 ± 0.0217, difference +0.0052, p = 0.737;
paired by matched seed the difference is +0.0123, p = 0.703, with the sign reversing across seeds (+0.068, −0.022, −0.009). **The prediction is not
supported on raw ECE.**

**After temperature scaling it does.** Ordinal 0.0491 ± 0.0101 vs cross-entropy 0.0317 ± 0.0052, difference +0.0174, p = 0.029. Cross-entropy
models lose about half their calibration error to a single scalar; the ordinal models keep most of theirs. That is the signature the mechanism
predicts: temperature scaling fixes uniform over- or under-confidence, and what remains is misfit that one parameter cannot repair.

**The direction of miscalibration differs too.** All three cross-entropy runs are **over**-confident (mean confidence minus accuracy +0.036, +0.053,
+0.078) and all fit T > 1 (1.23, 1.27, 1.33), the familiar pattern for modern networks. The ordinal runs scatter in both directions (−0.108 to
+0.070) with temperatures from 0.64 to 1.37, i.e. some are under-confident — unusual, and consistent with a loss that shrinks probability mass on
distant classes without any term anchoring the mass on the true one.

**Reading.** The improper-scoring-rule argument is sound in principle and is supported by the post-scaling comparison and by the erratic
temperatures, but not by raw ECE, which is where a reader would look first. At 3 seeds per arm, with raw ECE SDs around 0.02, this comparison is
underpowered; the post-scaling result rests on 6 runs against 3 and a p just under 0.05, so it should be treated as suggestive. The practical point
stands either way: if these grades were to be used with a confidence threshold, the ordinal model's outputs would need calibrating, and one
temperature would not be enough.

## Key finding F7 (Target B): the ordinal loss works, but on error magnitude rather than accuracy

Evidence: 6 runs, 3 matched seeds per arm — ordinal wm04 `outputs/runs/e50a1c6e6461/{0,1,2}` and cross-entropy
`outputs/runs/7dd7e51fb5d2/{0,1,2}`, identical configuration otherwise (`train_kl.sh` settings, `--wloss 0` for the CE arm).
Paired t-tests across matched seeds. `[DATA]`

| outcome | ordinal wm04 | cross-entropy | paired difference (ordinal − CE) | p |
|---|---|---|---|---|
| **distant-error share (\|d\|≥2)** | **0.1305 ± 0.0304** | **0.2412 ± 0.0175** | **−0.1107 [−0.1794, −0.0420]** | **0.020** |
| MSE | 0.4610 ± 0.0435 | 0.5521 ± 0.0376 | −0.0912 [−0.2401, +0.0577] | 0.119 |
| accuracy | 0.6727 ± 0.0081 | 0.6834 ± 0.0110 | −0.0107 [−0.0507, +0.0294] | 0.370 |
| under-call share | 0.5830 ± 0.1174 | 0.6352 ± 0.1072 | −0.0521 [−0.5781, +0.4738] | 0.711 |

**Which outcomes this design can resolve** (seeds for 80% power at the observed effect and the measured SD of the paired differences):

| outcome | observed effect | SD of paired differences | seeds needed | seeds we have |
|---|---|---|---|---|
| distant-error share | 0.1107 | 0.0277 | **3** | 3 ✓ |
| MSE | 0.0912 | 0.0599 | 6 | 3 ✗ |
| accuracy | 0.0107 | 0.0161 | 20 | 3 ✗ |
| under-call share | 0.0521 | 0.2117 | 132 | 3 ✗ |

- **The ordinal loss cuts distant errors from 24.1% to 13.1% of all errors, a 46% relative reduction**, in the same direction in all three matched
  seeds (ordinal 0.158 / 0.098 / 0.136 vs CE 0.237 / 0.226 / 0.261). This is the only pre-specified outcome adequately powered at our seed count,
  and it clears its threshold.
- **MSE moves the same way** (−0.0912, a 17% relative reduction) but is not significant at 3 seeds; it would need 6. MSE and the distant-error
  share measure nearly the same thing, since squared error is dominated by the ≥2-grade misses, so the consistent direction is expected.
- **Accuracy nominally favours cross-entropy** (+0.0107 for CE, p = 0.370, needing 20 seeds to resolve). This runs contrary to the paper's framing,
  which presents the ordinal loss as improving accuracy. We cannot show CE is better on accuracy; we can say we found no accuracy benefit from the
  ordinal loss, and that the point estimate leans the other way.

**Conclusion.** The paper's contribution is real, but it is an effect on the *magnitude* of errors, not on how many errors are made. A
distance-weighted loss moves predictions closer to the true grade when they are wrong; it does not make more of them right. The headline metric in
the paper, 5-class accuracy, is blind to exactly this: it scores a 1-grade miss and a 3-grade miss identically. So the paper reports its own
contribution in a metric that cannot show it, and the improvement it does claim in that metric is one our replication cannot reproduce. For KL
grading the distinction matters clinically — a KL4 knee called KL2 is a different failure from one called KL3 — which is the argument for the
ordinal loss in the first place, and it is better supported by our results than by the paper's own choice of evidence.

## Key finding F6 (Target E): automatic joint localisation costs nothing measurable, and the apparent gain on `auto_test` is a subset artefact

Evidence: `outputs/tables/T1_targetE_auto_vs_manual.csv` (`src/eval/auto_test_gap.py`), plus `T1_targetE_*_eval_auto.csv`. Four checkpoints
evaluated on both folds: the two shipped VGG-19 checkpoints and our best-by-validation wm04 (seed 0) and wm02 (seed 1) runs. `[DATA]`

**Naive comparison (different knees, confounded).** `auto_test` holds 1,526 of the 1,656 test knees — those the detector localised (D12).
Scored whole-fold against whole-fold, three of four models look *better* on the detector's crops: shipped wloss=1 0.7038 vs 0.6963, shipped
wloss=0 0.6920 vs 0.6926, our wm04 0.6710 vs 0.6636, our wm02 0.6868 vs 0.6866. Taken at face value this would say automation improves grading,
which is implausible.

**Like-for-like (same 1,430 knees, different crops).** Restricting both folds to the knees present in each with a known side isolates the crop
effect. The difference disappears:

| model | manual, matched | auto, matched | paired difference (auto − manual), 95% CI |
|---|---|---|---|
| shipped wloss=1 | 0.7042 | 0.7056 | +0.0014 [−0.0147, +0.0175] |
| shipped wloss=0 | 0.7007 | 0.6958 | −0.0049 [−0.0210, +0.0112] |
| ours wm04 seed 0 | 0.6734 | 0.6748 | +0.0014 [−0.0147, +0.0182] |
| ours wm02 seed 1 | 0.6944 | 0.6888 | −0.0056 [−0.0224, +0.0098] |

All four intervals contain zero and all four point estimates are under 0.6 accuracy points, well inside seed noise (sigma 0.0066, F5).

**The apparent gain is selection.** Scoring the *manual* crops, grouped by what the detector managed on that patient, shows the knees it missed
were the harder ones:

| model | patients with both crops found (1,430 knees) | with one crop (192 knees) | with no crop (34 knees) |
|---|---|---|---|
| shipped wloss=1 | 0.7042 | 0.6615 | 0.5588 |
| shipped wloss=0 | 0.7007 | 0.6354 | 0.6765 |
| ours wm04 seed 0 | 0.6734 | 0.5990 | 0.6176 |
| ours wm02 seed 1 | 0.6944 | 0.6458 | 0.5882 |

Every model grades the fully-detected patients best, and the partially-detected group 4–7 points worse, on identical manual crops. So `auto_test`
is an easier subset, which is what lifts the whole-fold numbers. The 34-knee no-crop group is too small to read closely (its estimates swing from
0.56 to 0.68 across models). This is consistent with D13: detector failures cluster by patient, pointing to whole-radiograph causes such as image
quality or positioning, and those same radiographs are harder to grade.

**Conclusion.** On the knees the detector finds, its crops are as good as the manual ones — the fully automatic pipeline loses nothing measurable
at this sample size. The honest statement of the cost of automation is not a grading penalty but a coverage penalty: 130 of 1,656 knees (7.9%)
receive no prediction at all, and they are disproportionately the difficult ones. A deployed system would have to route those to a human.
`[INF]` for that last inference; what is measured is the accuracy difference and the group gap.

## Key finding F5: run-to-run variance on this benchmark is larger than the margins separating published results

Evidence: six runs, identical configuration apart from the loss matrix and the seed (`outputs/tables/T1_target_wm0*_eval_seed*.csv`,
F4 table). `[DATA]` for our sigma; `[3P]` for the published ladder; `[INF]` for the comparison between them.

**Measured seed-to-seed SD of test accuracy, the first for this pipeline (D6).** Note: the figures in this entry predate the cross-entropy arm; pooled over all nine runs sigma = 0.0083, which is what replication_report.md section 3.4 uses. Per arm: wm04 0.0081 (0.6636 / 0.6793 / 0.6751), wm02 0.0046
(0.6878 / 0.6866 / 0.6793), **pooled sigma = 0.0066**, i.e. 0.66 accuracy points, or about 11 of the 1,656 test images. Across all six runs the
spread is 0.6636 to 0.6878, a range of 2.4 points. Other metrics vary more in relative terms: MAE SD 0.0194 / 0.0122, MSE SD 0.0435 / 0.0293,
QWK SD 0.0118 / 0.0097.

**Set against the published progression on this test set** (all `[3P]`, each a single reported number):

| Model | Reported accuracy | Gap to Chen | In units of our sigma |
|---|---|---|---|
| Chen et al. 2019, VGG-19 + ordinal loss | 69.69% | — | — |
| Yong et al., DenseNet-161-ORM | 70.23% | +0.54 pts | **0.8 sigma** |
| OsteoHRNet | 71.74% | +2.05 pts | 3.1 sigma |

The Chen-to-Yong improvement of 0.54 points is **smaller than one standard deviation of run-to-run noise** in our hands. Two of our own wm04 seeds
differ by 1.57 points, three times that margin, with nothing changed but the seed. The Chen-to-OsteoHRNet gap of 2.05 points is larger, about
3 sigma, so it is less likely to be noise, though a single run of each still cannot show that.

**None of these three papers reports seed variance, repeated runs, or confidence intervals** — each states one number per model. That is the
convention on this benchmark, and it is what makes small reported gains impossible for a reader to interpret: there is no published quantity
against which to judge whether a 0.5-point improvement exceeds the variability of the training procedure that produced it.

**Stated carefully.** This is a limitation of the benchmark's reporting conventions, not an accusation against any paper. Our sigma was measured
on our pipeline, on Apple MPS with torch 2.14, using one architecture (VGG-19); DenseNet-161 and HRNet may well be more or less stable, and the
authors' CUDA training may have had different variance. We cannot compute anyone else's sigma, and we do not claim their results are wrong. What
we can say is that on this dataset and split, with this architecture, differences below roughly 0.7 accuracy points are not distinguishable from
seed noise, and the literature reports differences of that size as improvements. A single reported number is compatible with a range of at least
+/- 0.7 points, which the reader is never shown. Recommendation for our own report: no accuracy comparison on this benchmark should be made
without repeated seeds, and every metric we publish carries both a seed SD and a patient-level CI.

## Key finding F4 (RESOLVED at 3 seeds per arm: NOT SUPPORTED as originally stated): wm02 vs wm04

Evidence: `outputs/tables/T1_targetA_eval_seed0.csv`, `T1_targetC_eval_wm02_seed0.csv`, `T2_targetC_directional_seed0.csv`,
`T2_targetC_recall_seed0.csv`. Two runs, seed 0, identical configuration apart from the loss weight matrix (same initialisation and
shuffle order): `outputs/runs/e50a1c6e6461/0` (wm04) and `outputs/runs/61715240c972/0` (wm02). `[DATA]` observed; `[INF]` for the conclusion.

| | wm04 (paper's attribution) | wm02 (released default) | paper |
|---|---|---|---|
| test accuracy | 0.6636 [0.6395, 0.6884] — paper **outside** | **0.6878 [0.6643, 0.7114] — paper inside** | 0.697 |
| test MAE | 0.3913 [0.3593, 0.4239] — paper **outside** | **0.3623 [0.3333, 0.3925] — paper inside** | 0.344 |
| test MSE | 0.5048 | **0.4638** | — |
| QWK | 0.8214 | **0.8394** | 0.846 `[3P]` |
| macro-F1 | 0.6397 | **0.6745** | — |
| under:over error ratio | 2.55 (p = 1.9 × 10⁻²⁵ vs symmetry) | **1.09 (p = 0.33)** | not reported |
| agreement with shipped `wloss=1` predictions | 1,247 / 1,656 = 75.3% | **1,371 / 1,656 = 82.8%** | — |
| best validation epoch | 4 (0.6610) | 7 (0.6550) | shipped filenames: 9 and 6 |

Paired differences on the same test images, wm02 minus wm04: accuracy **+0.0242 [+0.0024, +0.0447]**, MAE **−0.0290 [−0.0531, −0.0042]**,
MSE **−0.0411 [−0.0833, −0.0006]**; all three patient-bootstrap CIs exclude zero.

**Reading.** wm02 is closer to the shipped `wloss=1` checkpoint on every measured axis, including per-image agreement and the directional
profile (shipped 0.49 under-call share; wm02 0.52; wm04 0.72). The released code trains wm02 by default, since wm04 is commented out
(`loss_util.py:20-24` vs `:34-38`, D2). The most economical account is that the shipped checkpoints — and, by extension, the published
headline — came from **wm02** runs, and that the `wm04` credited by `test_kl.sh` and by the paper is a **bookkeeping error between sweeps**:
a mislabelled directory or a matrix commented back in after the result was produced. Nothing here suggests the numbers were fabricated; the
published accuracy is reproducible in our hands, just with a different matrix than the one named.

**VERDICT at 3 seeds per arm (2026-09-20): the seed-0 result did not hold.** Six runs, `outputs/runs/e50a1c6e6461/{0,1,2}` (wm04) and
`outputs/runs/61715240c972/{0,1,2}` (wm02); accuracies wm04 0.6636 / 0.6793 / 0.6751 and wm02 0.6878 / 0.6866 / 0.6793.

| metric | wm04 (mean ± SD) | wm02 (mean ± SD) | paired difference, wm02 − wm04 | p (paired t, n=3) |
|---|---|---|---|---|
| accuracy | 0.6727 ± 0.0081 | 0.6846 ± 0.0046 | **+0.0119 [−0.0148, +0.0386]** | 0.196 |
| MAE | 0.3712 ± 0.0194 | 0.3700 ± 0.0122 | −0.0012 [−0.0611, +0.0587] | 0.939 |
| MSE | 0.4610 ± 0.0435 | 0.4819 ± 0.0293 | +0.0209 [−0.1127, +0.1546] | 0.570 |
| QWK | 0.8340 ± 0.0118 | 0.8338 ± 0.0097 | −0.0002 [−0.0403, +0.0400] | 0.985 |

- The per-seed differences shrink sharply with seed: **+0.0242, +0.0072, +0.0042**. The seed-0 comparison that produced this finding was the
  largest of the three, and its patient-bootstrap CI excluded zero only because that CI covers test-set sampling, not training variance.
- wm02 seed 2 (0.6793) **ties** wm04 seed 1 (0.6793), so the claim that every wm02 run beats every wm04 run is false.
- On MAE, MSE and QWK the arms are indistinguishable, and MSE nominally favours **wm04**.
- Prediction agreement with the shipped `wloss=1` checkpoint still leans wm02 but the arms overlap: wm02 80.8% ± 2.1 (82.8 / 80.9 / 78.7)
  versus wm04 77.1% ± 1.5 (75.3 / 77.8 / 78.0). The best wm04 run (78.0%) exceeds the worst wm02 run (78.7%) by less than one SD.
- **Conclusion.** The evidence does not support the claim that the released checkpoints were trained with wm02 rather than wm04. It also does not
  establish the reverse: with n=3 and sigma ≈ 0.0066 this design cannot resolve differences of this size (about 29 seeds per arm would be needed
  for +0.0119 at 80% power, `outputs/tables/T2_power_analysis_measured.csv`). The matrix behind the shipped checkpoints remains unknown (D11).
- **What survives:** both matrices reproduce the published accuracy range, and D2's substantive point stands — the released code trains wm02 by
  default while the paper credits wm04, and no released artefact settles which produced the headline. The seed-0-only claim in the first version of
  this finding was mine and was premature: I drew it from a single paired comparison whose CI omitted the dominant source of variance.

## Notes arising while verifying (not yet numbered items)

- wm04 is asymmetric only in the KL0/KL1 pair: `W[0][1] = 3`, `W[1][0] = 4` (`loss_util.py:34-35`); every other off-diagonal pair is symmetric. `[CODE]`
- The repo README says the Mendeley archive also ships the "best models" (`README.md:15`). If `wm04/0.697-0.344.pth` is present, it can be evaluated directly as a check independent of retraining. `[CODE]`, to confirm at Stage 1.

## Run incidents

- **2026-09-20, wm02 seed 2, truncated at epoch 15 of 16.** The machine rebooted unexpectedly during the final epoch. The selected checkpoint
  (epoch 7, val accuracy 0.6646, the best of the 15 completed epochs) had been saved and was evaluated normally; only epoch 15 and its validation
  pass are missing. Epochs 10-14 scored 0.631-0.650, so epoch 15 displacing epoch 7 was unlikely but is not excluded. Reported as a 15-epoch run.

- **2026-09-19, wm02 seed 1, first attempt abandoned.** The run reached epoch 6 of 16 (best val accuracy 0.6743) and then stalled with no CPU
  progress for 40 minutes: a runaway process drove the load average to 19, the machine became unresponsive and was rebooted. The training loop has
  no resume support, so the run was restarted from epoch 0 rather than resumed; its partial log is kept at
  `outputs/runs/incidents/wm02_seed1_stalled_log.csv` and its 544 MB checkpoint was deleted. No completed run was affected.

## Data acquisition

| Field | Value |
|---|---|
| Source | Mendeley Data DOI 10.17632/56rmx5bjcr.1, file `KneeXrayData.zip` |
| Download URL | `https://data.mendeley.com/public-files/datasets/56rmx5bjcr/files/205a9a5d-5de5-4f06-8f63-e430ed23ca44/file_downloaded` (redirects to a public S3 object; no login or browser session required) |
| Local path | `data/raw/KneeXrayData.zip` (git-ignored, not committed) |
| Size | 7,171,571,746 bytes (7.17 GB) — matches Mendeley's `public-api` file listing exactly |
| SHA-256 | `3b4b93b3a3e2e2f059684f5d2b8bbd05aa7776d0199365fc6db51b93dc667505` — matches the hash Mendeley's public API reports for this file |
| Downloaded | 2026-09-17 |
| Status | Verified — checksum match, no mirror used |
