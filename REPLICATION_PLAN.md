# Replication Plan — Chen et al. (2019), *Computerized Medical Imaging and Graphics*

**Target paper:** Fully automatic knee osteoarthritis severity grading using deep neural networks with a novel ordinal loss
**Authors:** Pingjun Chen, Linlin Gao, Xiaoshuang Shi, Kyle Allen, Lin Yang
**Journal / year / vol / pages:** Computerized Medical Imaging and Graphics, 2019, 75, 84–92
**DOI:** 10.1016/j.compmedimag.2019.06.002
**PMID:** 31238184 · **PMC (author manuscript):** PMC9531250
**Affiliations:** J. Crayton Pruitt Family Dept. of Biomedical Engineering, University of Florida (Chen, Shi, Allen, Yang); Faculty of Electrical Engineering & Computer Science, Ningbo University (Gao)
**Authors' code:** https://github.com/PingjunChen/GradingKneeOA — MIT licence, 31 commits, `master` branch. (The paper text points to `PingjunChen/KneeAnalysis`; that repo was renamed to `GradingKneeOA`. Note the redirect in your report.)
**Authors' data:** Chen, Pingjun (2018), "Knee Osteoarthritis Severity Grading Dataset", Mendeley Data, V1, DOI **10.17632/56rmx5bjcr.1** — https://data.mendeley.com/datasets/56rmx5bjcr/1 (~7 GB). Derived from OAI (https://oai.epi-ucsf.org/datarelease/). Institution: University of Florida.

---

## 0. Evidence inventory — what I actually obtained, and what I didn't

Every factual claim below carries a tier tag. Use these tags in your final write-up; they are the difference between a replication and a book report.

| Tag | Meaning |
|---|---|
| `[ABS]` | Verbatim from the indexed abstract (PubMed / Elsevier / MD Anderson Pure — three independent copies, cross-checked, identical) |
| `[CODE]` | Read directly from the authors' released source, cloned from GitHub |
| `[DATA]` | From the Mendeley dataset record |
| `[3P]` | From peer-reviewed third-party papers that benchmarked against or reproduced Chen et al. |
| `[INF]` | My inference from the above — reasoned, not stated |
| `[GAP]` | Could not obtain; full article body is paywalled |

**Obtained:** abstract (3 sources, cross-checked), complete authors' source tree (both stages), dataset record, downstream benchmark tables.
**Not obtained:** article body — Elsevier paywall; PMC author manuscript served me a reCAPTCHA interstitial. **No supplementary materials are listed** on the PubMed record, the Elsevier landing page, or the Mendeley record. `[GAP]` I found no evidence supplementary files exist; treat "no supplement" as probable but unconfirmed.

**This matters less than it sounds.** For a computational paper, the released code *is* the methods section, and it is more precise than prose ever is. Several things below are knowable *only* from the code, and two of them contradict what the abstract implies. Say this explicitly in your report — it is a genuine reproducibility finding.

---

## 1. The study, dissected

### 1.1 Objective and design

`[ABS]` Knee OA severity is graded by the Kellgren–Lawrence (KL) system; the authors state that physician grading by visual inspection is subjective, varies between interpreters, and depends heavily on experience. The objective is to automate KL grading end-to-end from a full bilateral knee radiograph.

**Design:** `[ABS]` A two-stage supervised deep-learning pipeline on retrospective, cross-sectional imaging. Not a clinical study — no patients enrolled, no outcomes followed. Stage 1 detects the two knee joints in the radiograph; Stage 2 classifies each detected joint into KL 0–4.

**Hypothesis (stated implicitly, never as a formal H₁):** `[INF]` Two hypotheses are actually tested:
- **H1 (detection):** a single-anchor customised YOLOv2 exploiting the low size-variability of knee joints will localise joints accurately enough to feed an automatic grading stage.
- **H2 (grading, the novel claim):** replacing categorical cross-entropy with a distance-weighted ordinal loss — penalising a KL2→KL4 error more than a KL2→KL3 error — improves grading accuracy and MAE, because KL grades are ordered, not nominal.

H2 is the paper's contribution and is the thing worth replicating. `[GAP]` The paper's own framing of these hypotheses is in the body text I could not retrieve.

### 1.2 Data and sample

`[ABS]` `[DATA]` Baseline X-ray images from the **Osteoarthritis Initiative (OAI)**. The Mendeley release is the authors' pre-organised derivative containing data for both the detection and the grading stage.

`[CODE]` Reconstructed from `DetJoint/preprocess/split_train_val_test.py`:
- The unit of sampling is the **patient**, keyed by an ID with an `L`/`R` suffix per knee.
- A file `baselineKLG.json` maps `<patientID><L|R>` → KL grade.
- Each patient contributes one radiograph (`<ID>.png`) plus a ground-truth annotation (`<ID>_gt.mat`) containing the two joint bounding boxes.
- The grading dataset is `kneeKL224` — pre-cropped, 224×224 knee-joint images, foldered by KL grade.

`[3P]` The held-out grading test set is **1,656 images** — confirmed independently by three later papers that use the identical split (OsteoHRNet; VL-OrdinalFormer; ClinNet). `[3P]` The full KL-graded image set is commonly cited as **8,260** images.

**Inclusion/exclusion criteria:** `[GAP]` Not recoverable. The code consumes an already-filtered image directory; whatever OAI-level filtering the authors applied (image quality, missing KLG, laterality) happened upstream and is not in the release. **Document this as an irreducible gap.** You inherit their cohort; you cannot audit its construction.

### 1.3 Variables

| Variable | Role | Definition | Source |
|---|---|---|---|
| Knee-joint bounding box | Stage-1 outcome | 2 boxes per radiograph, from `<ID>_gt.mat` | `[CODE]` |
| KL grade 0–4 | Stage-2 outcome (ordinal, 5 levels) | From `baselineKLG.json`, cast via `int(v)` | `[CODE]` |
| Cropped joint image | Stage-2 predictor | 224×224 RGB-replicated grayscale PNG | `[CODE]` |
| Laterality (L/R) | Split key only | Patients binned by the **right** knee's KL grade for stratification | `[CODE]` |

No clinical covariates. No age, sex, BMI, or site. **There are no confounders to adjust for, because there is no causal claim** — this is a prediction study. Do not import regression-style covariate language into your write-up; it would be wrong.

### 1.4 Split — the single most important methodological fact

`[CODE]` `DetJoint/preprocess/split_train_val_test.py`:

```python
np.random.seed(1234)
# patients binned by the RIGHT knee's KL grade, then shuffled within bin
if k.endswith("L"): continue
cls_dict[str(int(v))].append(k[:-1])
...
train: [:int(len*0.7)]   val: [0.7:0.8]   test: [0.8:]
# both knees of a patient are copied into the same fold
```

Four things follow, and you should state all four:

1. **The split is patient-level, not image-level.** Both knees of a patient land in the same fold. There is **no left/right leakage**. This is correct practice and the authors did it right — say so, because most commentary on this dataset assumes otherwise.
2. **Stratification is by the right knee's grade only.** The left knee's grade rides along. Knees are bilaterally correlated, so this approximately stratifies both, but it is an approximation, not exact stratification. `[INF]` Worth quantifying: report the realised KL distribution per fold.
3. **Ratios are 70 / 10 / 20**, applied within each KL stratum.
4. **`np.random.seed(1234)` makes the split deterministic** — but only if you regenerate it from the same patient list with the same NumPy version. You will not need to: the Mendeley release ships the folds already materialised. Use the shipped folds. Regenerating risks a silently different partition.

### 1.5 Stage 1 — knee joint detection

`[CODE]` `DetJoint/yolo_v2/cfgs/config_knee.py`:
- Customised YOLOv2 (Darknet backbone), **a single anchor box** `[67.05, 65.61]` (w×h) — the paper's core detection insight is that knee joints vary little in size, so one anchor suffices. The config retains commented-out 2/3/4/5/6-anchor alternatives, i.e. the ablation.
- Input normalisation: `rgb_mean = [0.431]*3`, `rgb_var = [0.0872]*3` (computed on the detection training set by `train/cal_mean_var.py`).
- `iou_thresh = 0.6`, `object_scale = 5.0`, `noobject_scale = 1.0`, `coord_scale = 1.0`.
- **`class_scale = 0.0`** — the YOLO classification head is switched off. Stage 1 is pure localisation; it does **not** predict KL grade despite `label_names = ["0".."4"]` being declared.
- **`w_loss = False`** — the ordinal loss is *not* used in Stage 1.
- Evaluation threshold: **`JIthresh = 0.75`** (Jaccard index), with `0.50` present but commented out.

`[ABS]` Reported: **mean Jaccard index 0.858**, **recall 92.2%** at JI threshold 0.75.

`[CODE]` `DetJoint/eval/model_eval.py` hard-codes the detection ablation figure — recall vs. number of anchor boxes, with and without weight decay:

| #anchors | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| with weight decay | **0.922** | 0.868 | 0.902 | 0.872 | 0.871 | 0.855 |
| no weight decay | 0.911 | 0.864 | 0.865 | 0.856 | 0.851 | 0.828 |

This is a directly reproducible figure with the authors' own numbers baked in. The 0.922 at one anchor is the abstract's 92.2%.

### 1.6 Stage 2 — KL grading (the part you will replicate)

`[3P]` Preprocessing chain, as described by a 2026 paper explicitly replicating Chen's protocol: YOLOv2 localisation → **1.3× region-of-interest expansion** → resize to 224×224. `[CODE]` Consistent with the dataset directory name `kneeKL224` and with the absence of any `Resize` transform in the loader.

`[CODE]` `ClsKL/utils/loader.py` — the complete preprocessing, which is **much thinner than you would guess**:

```python
pixel_mean, pixel_std = 0.66133188, 0.21229856
train: ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.3)
       → ToTensor() → Normalize([mean]*3, [std]*3)
val/test/auto_test: ToTensor() → Normalize([mean]*3, [std]*3)
```

**No flips. No rotation. No cropping. No resizing.** The only augmentation is colour jitter — applied to effectively grayscale radiographs, where `saturation` and `hue` jitter are close to meaningless on a 3×-replicated gray channel. Note this; it is a defensible criticism and a ready-made ablation.

`[CODE]` `ClsKL/utils/loader.py` declares **four active phases**: `train`, `val`, `test`, `auto_test`.
- `test` = manually annotated joint crops.
- `auto_test` = crops produced by the Stage-1 detector, i.e. the **fully automatic** pipeline.

`[INF]` The headline 69.7% is on `test` (see §1.8). The `test` vs `auto_test` gap is the true cost of automating localisation, and reproducing **both** is what makes your replication complete rather than partial. Most downstream papers only ever quote the manual number.

`[CODE]` The loader also defines transforms for `most_test` and `most_auto_test` — MOST-cohort external validation — but these phases are **not in the active `phases` list** and no MOST data ships with the release. Evidence of an external-validation arm that did not make the public release. Flag it; do not claim you can run it.

**Architectures** `[CODE]` `ClsKL/utils/model.py`: ImageNet-pretrained ResNet-18/34/50/101/152, VGG-16/19 (± BN), DenseNet-121/169/201, InceptionV3. In every case the final classifier layer is replaced with `Linear(in_features, 5)`. For VGG, `classifier[6]` is popped and replaced.

**The ordinal loss** `[CODE]` `ClsKL/utils/loss_util.py` — this is the paper's contribution, and here is exactly what it computes:

```python
p = softmax(outputs, dim=1)                 # (B, 5)
W_adj = W_init + 1.0; fill_diagonal(W_adj, 0)
class_hot[i, :] = W_adj[true_label[i], :]   # row = TRUE grade, col = PREDICTED grade
loss = torch.sum((p * class_hot) ** 2) / batch_size
```

Four candidate weight matrices are in the file. The **uncommented default is wm02**:

```
wm02 = [[1,3,5,7,9],[3,1,3,5,7],[5,3,1,3,5],[7,5,3,1,3],[9,7,5,3,1]]
```

**But the best model is not wm02.** `[CODE]` `ClsKL/test/test_kl.sh`:

```bash
--model_dir "../../data/ClsKLData/models/model_matrix/wm04/" \
--best_model_name "0.697-0.344.pth"
```

The 69.7% / 0.344 checkpoint lives under **`wm04`**:

```
wm04 = [[1,3,6,7,9],[4,1,4,5,7],[6,4,1,3,5],[7,5,3,1,3],[9,7,5,3,1]]
```

**This is a real discrepancy and your first reproducibility finding: the released code's default loss matrix is not the one that produced the published headline result.** Anyone who clones the repo and runs `train_kl.sh` unmodified trains wm02 and will not reproduce 69.7%.

`[INF]` wm04 is also the only **asymmetric** matrix of the four: `W[0][1] = 3` but `W[1][0] = 4`. Calling a true KL1 knee "KL0" (missing early OA) is penalised more than calling a true KL0 knee "KL1" (a false alarm). That is a clinically sensible asymmetry the abstract never mentions. It is worth a paragraph in your discussion.

Note also that the loss **squares** the probability-weight product and is normalised by batch size, not by class count. It is not a weighted cross-entropy; it has no log term. Its gradient behaviour differs substantially from CE. Do not describe it as "weighted cross-entropy" — that would be wrong.

**Training configuration** `[CODE]` `ClsKL/train/train_kl.sh` + `train_kl.py` defaults + `train_eng.py`:

| Setting | Value |
|---|---|
| Backbone (best) | VGG-19, ImageNet-pretrained, **not** batch-norm variant |
| Optimiser | SGD, momentum **0.9** |
| Initial LR | **5.0e-4** |
| LR schedule | `lr = init_lr * 0.8 ** (epoch // 5)` — ×0.8 every 5 epochs, floor 1e-8 |
| Weight decay | **5.0e-4** |
| Epochs | **16** (script) / 12 (argparse default) |
| Batch size | **24** (script) / 32 (argparse default) |
| `--wloss` | **1** (ordinal loss on) |
| Fine-tuning scope | **All layers** — no freezing anywhere in the code |

`[INF]` The `.sh` script is the authoritative configuration; argparse defaults are stale. Use 16 epochs / batch 24.

**Model selection** `[CODE]` `train_eng.py`: the best model is chosen by **validation accuracy** (`if phase == "val" and epoch_acc >= best_acc`). Correct. But note — at every validation improvement the code *also* evaluates the test set and writes the test accuracy and MSE into the checkpoint filename. Selection itself never reads the test set, so this is not leakage, but it does mean the authors saw test performance repeatedly during development. Report it neutrally as a design observation, not an accusation.

### 1.7 Metrics — exact definitions, from the code

`[CODE]` `ClsKL/utils/eval_util.py`. All metrics are computed from the 5×5 confusion matrix `C`:

```python
cof_mat[i, j] = |i - j| ** poly_num
metric = sum(C * cof_mat) / sum(C)
```

- **Accuracy** = `trace(C) / sum(C)`
- **MAE** = `poly_num=1` — the function is named `ordinal_mse` but is printed as `ABE` in `eval_model`. **This is the paper's 0.344.**
- **MSE** = `poly_num=2` — used during training-time checkpointing.

Naming trap: `ordinal_mse(C, poly_num=1)` returns **MAE**, not MSE. If you read the function name and not the argument you will report the wrong metric. `[CODE]` `train_eng.py` checkpoints on `poly_num=2` (MSE) while `eval_model` prints `poly_num=1` (MAE) — so the `0.344` in the filename `0.697-0.344.pth` is, by the filename-writing code path, an **MSE**, yet the abstract calls 0.344 an MAE. `[INF]` These cannot both be true for the same confusion matrix unless errors are almost entirely ±1 (where |d| = d² = 1). That is in fact roughly the case for KL grading. **Resolve this empirically in your replication — compute both from your confusion matrix and report them side by side.** This is your second reproducibility finding.

**No QWK, no AUC, no F1, no CI, no significance test anywhere in the released code.** `[3P]` Later papers computed Chen's QWK as **0.8460** for benchmarking. `[GAP]` Whether the paper itself reports QWK is unknown to me.

### 1.8 Headline results to hit

| # | Result | Value | Tier |
|---|---|---|---|
| R1 | Joint detection, mean Jaccard index | **0.858** | `[ABS]` |
| R2 | Joint detection, recall @ JI ≥ 0.75 | **92.2%** | `[ABS]` |
| R3 | Detection ablation, recall by #anchors × weight decay | table in §1.5 | `[CODE]` |
| R4 | **KL grading accuracy, VGG-19 + ordinal loss (wm04)** | **69.7%** (69.69%) | `[ABS]` `[3P]` |
| R5 | **KL grading MAE** | **0.344** | `[ABS]` `[3P]` |
| R6 | 5×5 confusion matrix on 1,656 test images | shape known, values `[GAP]` | `[3P]` |
| R7 | Ordinal loss > cross-entropy ablation | direction stated, values `[GAP]` | `[INF]` |
| R8 | Architecture comparison (ResNet/VGG/DenseNet/InceptionV3) | VGG-19 best; values `[GAP]` | `[ABS]` |
| R9 | Weight-matrix comparison (wm01–wm04) | wm04 best; values `[GAP]` | `[CODE]` |
| R10 | `auto_test` (fully automatic) grading performance | `[GAP]` | `[CODE]` |
| R11 | Grad-CAM saliency figures | qualitative | `[CODE]` |

External benchmark ladder for context `[3P]`: Chen VGG-19-ordinal 69.69% / MAE 0.344 / QWK 0.846 → Yong DenseNet-161-ORM 70.23% / 0.330 / 0.861 → OsteoHRNet 71.74% / 0.311 / 0.869. Also `[3P]`: Tiulpin Deep Siamese CNN 66.71%. Your replication slots into this ladder; do not expect to top it, and do not try.

---

## 2. What you can replicate, and what you can't

### Fully replicable
- **R4, R5, R6** — the core grading result, on the authors' own splits, with their own loss. This is your primary target.
- **R7, R8, R9** — the three ablations. All are runnable because the code exposes every knob (`--wloss`, `--net_type/--depth`, the four weight matrices). R9 in particular has *never* been published in a form I could find, and reproducing it resolves the wm02/wm04 discrepancy.
- **R10** — `auto_test` evaluation, if the Mendeley archive ships that folder.
- **R11** — Grad-CAM, via `ClsKL/utils/grad_cam.py` (targets VGG-19 `features` layer `"35"`).
- **R3** — only as a *figure regeneration* from the authors' hard-coded numbers. Genuinely re-running the anchor ablation means retraining YOLOv2 six times; out of scope.

### Replicable only with caveats
- **R1, R2 (detection)** — requires the `DetKnee` portion of the archive plus a compiled YOLOv2 with Cython/CUDA NMS extensions (`nms_kernel.cu`, `bbox.pyx`, `yolo.pyx`, `make.sh`). This is 2018-era build tooling and will fight you on a modern toolchain. **Decision: skip Stage-1 retraining.** Consume the pre-cropped `kneeKL224` images, and if `auto_test` ships, you inherit the detector's output without rebuilding it.

### Not replicable
- **Cohort construction** — `[GAP]` OAI-level inclusion/exclusion is not recoverable.
- **MOST external validation** — code hooks exist, data does not ship, and raw MOST is access-gated (NIA Aging Research Biobank application). Do not promise this.
- **Exact numerical identity.** The original ran PyTorch ~0.4 / Python 2 on unspecified hardware with **no seed set in the training script** (`np.random.seed(1234)` governs the *split* only; `train_kl.py` sets no torch/numpy/random seed). Run-to-run variance is therefore baked into the original result. You cannot hit 0.697 exactly, and if you do it is luck. **Your target is the interval, not the point.**

---

## 3. The code will not run as-is — a concrete port list

This is worth real credit in your write-up: "the released code is not executable on a 2026 Python stack" is a reproducibility finding, and fixing it is a contribution. Every item below I read directly in the source.

| File | Breakage | Fix |
|---|---|---|
| `utils/loss_util.py` | `dtype=np.float` | Removed in NumPy ≥1.24 → `dtype=float` |
| `utils/train_eng.py` | `from torch_util import LRScheduler`, `from loss_util import ...`, `from eval_eng import ...` | Python-2 implicit relative imports → `from .torch_util import ...` etc. |
| `utils/model.py` | `models.vgg19(pretrained=True)` | Deprecated in torchvision ≥0.13 → `weights=VGG19_Weights.IMAGENET1K_V1` |
| `utils/train_eng.py` | `torch.autograd.Variable(...)` | No-op since PyTorch 0.4; strip it |
| `utils/train_eng.py` | `torch.save(model.cpu(), path)` — pickles the whole module | `torch.load` defaults to `weights_only=True` in torch ≥2.6 and will refuse it → refactor to `state_dict()` |
| `utils/eval_eng.py` | `import deepdish as dd` | Unmaintained, pulls an old HDF5 stack; it is unused in the code paths you need → remove the import |
| `utils/train_eng.py` | `running_loss.cpu().tolist()` on a 0-dim tensor | → `.item()` |
| `utils/loss_util.py` | `.cuda()` hard-coded | → `.to(device)` so you can debug on CPU |
| `train_kl.py` | No seed set | Add seeding — **and record that the original had none** |
| `DetJoint/yolo_v2/utils/*` | `.pyx` / `.cu` extensions, `make.sh` | Only needed for Stage 1, which you are skipping |

**Rule: port, don't rewrite.** Every change goes in a `PORTING_NOTES.md` with the original line and your replacement. If you rewrite the training loop from scratch you are no longer replicating Chen et al., you are writing a new paper that happens to use their data. Keep the loss function character-for-character equivalent in arithmetic.

---

## 4. Reproduction target map

### Target A — primary

- **Paper:** R4 / R5, headline grading result
- **Analysis:** VGG-19 (ImageNet-pretrained, all layers fine-tuned), ordinal loss **wm04**, SGD(lr 5e-4, momentum 0.9, wd 5e-4), ×0.8 LR decay every 5 epochs, 16 epochs, batch 24, ColorJitter-only augmentation, best epoch by val accuracy
- **Variables:** X = 224×224 cropped joint image; Y = KL ∈ {0,1,2,3,4}
- **Reported:** accuracy 69.7%, MAE 0.344, n_test = 1,656
- **You produce:** `outputs/tables/T1_primary.csv` — accuracy, MAE, MSE, QWK, macro-F1, per-class precision/recall/F1, each with bootstrap 95% CI; plus `outputs/figures/F1_confusion_matrix.png`
- **Compare:** point estimate against 0.697 / 0.344; **and** whether 0.697 falls inside your bootstrap CI
- **If it disagrees:** wrong weight matrix (wm02 vs wm04); VGG-19 vs VGG-19-BN; epochs 12 vs 16; batch 32 vs 24; torchvision weight-version drift in ImageNet initialisation; seed variance; a different materialised split

### Target B — ordinal-loss ablation (the paper's actual claim)

- **Paper:** R7
- **Analysis:** identical config, `--wloss 0` (cross-entropy) vs `--wloss 1` (wm04)
- **You produce:** `T2_loss_ablation.csv`, ≥5 seeds per arm
- **Compare:** does ordinal loss beat CE on accuracy **and** MAE, and does the MAE gain exceed the accuracy gain? (The ordinal loss is designed to shrink *distant* errors, so MAE should improve more than accuracy. If accuracy improves but MAE doesn't, the mechanism claimed in the paper is not what's operating.)
- **This is the highest-value single experiment in the whole project.** The paper's novelty stands or falls here.

### Target C — weight-matrix ablation

- **Paper:** R9 `[CODE]`-only
- **Analysis:** wm01, wm02, wm03, wm04, ≥3 seeds each
- **Compare:** is wm04 actually best? Does the released default wm02 underperform it, and by how much?
- **Publishable in its own right** — this resolves a live inconsistency in a well-cited repo.

### Target D — architecture comparison

- **Paper:** R8
- **Analysis:** ResNet-34/50, VGG-16/19, DenseNet-121/169, InceptionV3 (note: 299×299 input — check whether `kneeKL299` ships; if not, exclude it and say why), all with wm04
- **Compare:** does VGG-19 win, as claimed?

### Target E — manual vs automatic test set

- **Paper:** R10
- **Analysis:** best model, evaluated on `test` and on `auto_test`, no retraining
- **Compare:** size of the degradation. This is the honest cost of "fully automatic" in the title.

### Target F — Grad-CAM

- **Paper:** R11
- **Analysis:** `grad_cam.py`, VGG-19 `features` layer 35
- **Compare:** qualitative — does activation sit on the joint space, or on image borders and laterality markers?

---

## 5. Extension — beyond reproduction

Reproduction alone is a weak project. These four additions are cheap, defensible, and use only what you already have. Each attacks a specific gap in the original.

**E1 — Uncertainty on every number.** The paper reports bare point estimates with no CI and no seed control. Run 5 seeds per configuration; report mean ± SD across seeds and stratified bootstrap 95% CIs (2,000 resamples over test images) within each run. Then ask the question the paper cannot answer: *is the ordinal-vs-CE gap larger than seed noise?* Paired comparison across matched seeds, report the difference with a CI. If the gap is inside the noise band, that is a finding and you report it as one.

**E2 — Ordinal-aware, imbalance-aware evaluation.** Accuracy on a dataset where KL0 dominates is a misleading headline. Add QWK (comparable to `[3P]` 0.846), macro-F1, per-class recall, and an adjacent-vs-distant error decomposition (fraction of errors at |d|=1 vs |d|≥2). The ordinal loss should shift mass from distant to adjacent errors — show the shift directly, or show it doesn't happen.

**E3 — Calibration.** Never reported in this literature. Reliability diagram, ECE, and temperature scaling on the validation fold. A grading model that outputs a confident wrong KL2 is clinically worse than one that says "KL1 or KL2, unsure". Note that the ordinal loss squares softmax probabilities and has no log term — **there is a specific reason to expect it to be badly calibrated**, and that is a testable prediction rather than a fishing expedition.

**E4 — Augmentation ablation.** The original augments with ColorJitter including hue and saturation, on grayscale images. Test three arms: (a) as published, (b) no augmentation, (c) geometrically sensible augmentation (small rotation + horizontal flip). If (a) ≈ (b), the published augmentation is doing nothing, and you have shown it.

Deliberately **not** included: swapping in a modern backbone. It adds nothing methodologically and it is exactly the "I trained a newer AI model" move you said you want to avoid.

---

## 6. Statistical analysis plan

**Primary outcome:** 5-class accuracy on the held-out test set (n = 1,656), for VGG-19 + wm04.
**Co-primary:** MAE, computed as `sum(C ⊙ |i−j|) / sum(C)` to match the authors' estimator exactly.
**Secondary:** MSE, QWK (quadratic weights), macro-F1, per-class recall, ECE, adjacent/distant error split.

**Uncertainty.** Two distinct sources, kept separate:
- *Sampling* variability → stratified bootstrap over test images, 2,000 resamples, percentile CIs, resampling **at patient level** to respect the bilateral correlation between a patient's two knees. Naïve image-level bootstrapping will give CIs that are too narrow.
- *Training* variability → ≥5 seeds per configuration, report mean ± SD.

**Comparisons.**
- Ordinal vs CE (Target B) and wm04 vs wm02 (Target C): paired across matched seeds; report mean difference with bootstrap CI. Use a paired permutation test rather than a t-test — n = 5 seeds is far too small to lean on normality.
- Architecture comparison (Target D): descriptive with CIs. It is a 7-way comparison and you are not powered for pairwise inference; do not pretend otherwise.

**Multiple comparisons.** Pre-register that Target B is the single confirmatory test. Everything else is exploratory and reported with CIs but no p-values. If you insist on family-wise control across the ablations, use Holm–Bonferroni and say so up front. **Pre-registering "one confirmatory test" is the stronger and more honest choice** — write your analysis plan into the repo and commit it *before* you run anything.

**Leakage controls, to be asserted in code, not assumed:**
1. No patient ID appears in more than one fold. Assert programmatically and fail loudly.
2. No image filename appears in more than one fold.
3. Test set is touched exactly once per configuration, after the val-selected checkpoint is frozen.
4. Temperature scaling (E3) is fitted on **validation only**, never on test.
5. No hyperparameter is chosen by looking at test performance — and note explicitly that the original code's checkpoint-naming behaviour exposed test metrics during training, which you are not replicating.

**Missing data.** None in the imaging pipeline — images either load or they don't. But count and report: images that fail to load, class-folder counts per fold, and any mismatch between your realised counts and the expected 1,656 test / 8,260 total.

---

## 7. The Claude Code project

### Repository layout

```
knee-oa-replication/
├── CLAUDE.md                       # standing instructions for Claude Code
├── README.md                       # what/why/how-to-rerun
├── ANALYSIS_PLAN.md                # committed BEFORE any model runs
├── PORTING_NOTES.md                # every deviation from the authors' code
├── DISCREPANCY_LOG.md              # running register, appendix of final report
├── environment.yml / requirements.txt
├── Makefile                        # make data | port | train | eval | report
├── data/
│   ├── raw/                        # Mendeley archive, READ-ONLY, checksummed
│   ├── interim/
│   └── processed/
│       └── manifests/              # per-fold CSV: path, kl, patient_id, laterality
├── external/
│   └── GradingKneeOA/              # authors' code, pinned commit, UNMODIFIED
├── src/
│   ├── data/            inventory.py  build_manifests.py  verify_splits.py
│   ├── models/          build.py  ordinal_loss.py  weight_matrices.py
│   ├── train/           train.py  schedule.py
│   ├── eval/            metrics.py  bootstrap.py  calibration.py  gradcam.py
│   └── report/          tables.py  figures.py  compare_to_paper.py
├── configs/                        # one YAML per run; hash goes in the run dir
├── outputs/
│   ├── runs/<config_hash>/<seed>/  # checkpoint, per-epoch log, predictions.csv
│   ├── tables/
│   └── figures/
└── reports/
    └── replication_report.md
```

Raw data is never written to. Every transformation is a script. Every run writes `predictions.csv` (image, patient_id, true_kl, pred_kl, p0..p4) so **all metrics are recomputable without re-running the model** — this single decision will save you days.

### `CLAUDE.md` — paste this into the repo root first

```markdown
# Project: Replication of Chen et al. 2019 (CMIG 75:84-92, DOI 10.1016/j.compmedimag.2019.06.002)

## Ground rules
- The authors' code in external/GradingKneeOA is READ-ONLY reference. Never edit it.
  Port into src/ and log every deviation in PORTING_NOTES.md with original line + replacement.
- data/raw/ is READ-ONLY. Never write, move, or delete anything under it.
- No metric is ever reported without a confidence interval.
- The test set is evaluated once per frozen configuration. Never tune against it.
- If a result disagrees with the paper, investigate and log it. NEVER adjust the
  method to close the gap. "Original found X, we found Y" is the correct output.
- Every script is deterministic given its config + seed. Seeds are explicit and logged.
- Log package versions to outputs/runs/<hash>/env.json on every run.

## Authoritative reference values (do not overwrite)
- Test set n = 1656; full dataset ~8260 images
- VGG-19 + ordinal loss wm04: accuracy 0.697, MAE 0.344
- Third-party computed QWK for this model: 0.846
- Detection: mean Jaccard 0.858, recall 0.922 @ JI>=0.75
- Split: PATIENT-level, stratified by RIGHT knee KL, 70/10/20, np seed 1234

## Known traps
- ordinal_mse(C, poly_num=1) returns MAE, not MSE. Read the argument, not the name.
- Released default weight matrix is wm02; the published best model used wm04.
- No seed in the original train_kl.py. Original results carry unquantified run variance.
- ColorJitter is the ONLY augmentation. No flips, no rotation, no resize.
- VGG-19 is the non-BN variant.
- Split stratifies on the right knee only; the left rides along.
```

### Execution sequence — prompts to give Claude Code, in order

**Stage 0 — scaffold**
```
Read the paper-replication plan in REPLICATION_PLAN.md. Create the repository
structure described in section 7, write CLAUDE.md verbatim from that section,
initialise git, and clone https://github.com/PingjunChen/GradingKneeOA into
external/ at a pinned commit. Record the commit SHA in PORTING_NOTES.md.
Do not modify anything under external/.
```

**Stage 1 — acquire and inventory**
```
Download the Mendeley dataset DOI 10.17632/56rmx5bjcr.1 into data/raw/.
Record SHA-256 of the archive. Then write src/data/inventory.py that WITHOUT
modifying anything reports: full directory tree to depth 4; per-directory file
counts and extensions; for kneeKL224, the image count per {train,val,test,auto_test}
x {0,1,2,3,4}; image dimensions and mode for a 200-image sample; total size.
Write the output to outputs/tables/T0_inventory.csv and print a summary.
```
*Check before proceeding:* test total must be **1,656**. If it isn't, stop and diagnose — you have a different release than the one the literature benchmarks against. Also confirm whether `auto_test` and any `DetKnee`/`kneeKL299` directories are present; that decides whether Targets E and D-InceptionV3 are live.

**Stage 2 — manifests and leakage audit**
```
Write src/data/build_manifests.py producing data/processed/manifests/{train,val,test,auto_test}.csv
with columns: filepath, kl_grade, patient_id, laterality. Derive patient_id and
laterality by parsing filenames; if the scheme is ambiguous, print 20 example
filenames and stop for my decision rather than guessing.

Then write src/data/verify_splits.py asserting: (1) no patient_id in more than one
fold, (2) no filepath duplicated across folds, (3) both knees of any patient are in
the same fold. Emit the realised KL distribution per fold as
outputs/tables/T0_split_audit.csv. Any assertion failure must raise, not warn.
```
*This is the single most important check in the project.* If assertion (1) fails, every downstream number is inflated and you must say so.

**Stage 3 — port the authors' code**
```
Port external/GradingKneeOA/ClsKL into src/, fixing exactly the issues in section 3
of REPLICATION_PLAN.md and nothing else. Requirements:
- src/models/ordinal_loss.py must be ARITHMETICALLY IDENTICAL to the authors'
  weighted_loss: softmax, row-of-true-label weights, elementwise product, SQUARED,
  summed, divided by batch size. No log term. No class normalisation.
- src/models/weight_matrices.py holds all four matrices wm01-wm04 exactly as in
  loss_util.py, with W+1 and zeroed diagonal applied identically.
- Write a unit test comparing your loss against a hand-computed value for a
  3-sample, 5-class toy batch under wm04. It must match to 1e-6.
- Log every change to PORTING_NOTES.md as: file, original line, replacement, reason.
```

**Stage 4 — primary run (Target A)**
```
Implement src/train/train.py reproducing the authors' configuration exactly:
VGG-19 non-BN ImageNet-pretrained, final classifier layer -> 5 classes, all layers
trainable; SGD lr=5e-4 momentum=0.9 weight_decay=5e-4; lr = 5e-4 * 0.8**(epoch//5);
16 epochs; batch 24; train transform ColorJitter(0.3,0.3,0.3,0.3) then ToTensor then
Normalize([0.66133188]*3,[0.21229856]*3); val/test transform without ColorJitter;
loss = ordinal wm04; select checkpoint by best VALIDATION accuracy.

Add explicit seeding and log the seed. Write per-epoch train/val loss and accuracy
to outputs/runs/<hash>/<seed>/log.csv. After training, evaluate the selected
checkpoint ONCE on test and write predictions.csv with columns
image, patient_id, true_kl, pred_kl, p0..p4. Run seeds 0-4.
```

**Stage 5 — metrics**
```
Write src/eval/metrics.py computing, from any predictions.csv: confusion matrix;
accuracy; MAE and MSE using the authors' confusion-matrix estimator (verify both
against sklearn equivalents and report if they differ); QWK; macro-F1; per-class
precision/recall/F1; adjacent (|d|=1) vs distant (|d|>=2) error fractions.

Write src/eval/bootstrap.py giving 95% percentile CIs via 2000 stratified
resamples AT PATIENT LEVEL, not image level.

Produce outputs/tables/T1_primary.csv (mean +/- SD across seeds, plus within-seed
CIs) and outputs/figures/F1_confusion_matrix.png.
```

**Stage 6 — comparison**
```
Write src/report/compare_to_paper.py holding the paper's reported values as
constants with source tags, and emitting outputs/tables/T_comparison.csv with
columns: metric, paper_value, our_mean, our_sd, our_95CI, absolute_difference,
paper_value_inside_our_CI (bool), evidence_tier.
Print a plain-language verdict per metric. Do not editorialise in the CSV.
```

**Stage 7 — ablations (Targets B, C, D, E)** — same harness, sweep `configs/`. Run Target B first; it carries the paper's actual claim.

**Stage 8 — extension (E1–E4)** — calibration, augmentation ablation, error decomposition.

**Stage 9 — report**
```
Generate reports/replication_report.md in IMRaD form. Every quantitative claim
cites the table or figure it came from. Include DISCREPANCY_LOG.md as an appendix.
State plainly where we match the paper and where we do not, and give the most
likely mechanism for each divergence WITHOUT having altered any method to reduce it.
```

### Environment

Pin and record: `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `matplotlib`, `pillow`, `pyyaml`, `tqdm`. Nothing exotic — no `deepdish`, no Cython extensions, since you are skipping Stage 1.

**Compute:** VGG-19 at 224×224 over ~5,800 training images, 16 epochs, batch 24. On a free-tier Colab T4 expect roughly 3–6 minutes per epoch, so ~1–1.5 hours per run. Five seeds ≈ 6 hours. The full ablation matrix (B + C + D) is 30–50 runs — this is the real budget constraint. Mitigations: run ablations at 3 seeds instead of 5; use ResNet-34 rather than VGG-19 for the *augmentation* ablation (E4) since it's ~4× cheaper and the question is architecture-independent; keep VGG-19 only where you are comparing against the paper. Storage: ~7 GB raw + ~550 MB per VGG-19 checkpoint — **save only the selected checkpoint per run, not per epoch**, or you will fill Drive by week 3.

---

## 8. Discrepancy register — seed it with these on day one

Open `DISCREPANCY_LOG.md` immediately and pre-populate. These are already known before you run anything:

1. Repo named in the paper (`KneeAnalysis`) differs from the live repo (`GradingKneeOA`).
2. Released default loss matrix (wm02) ≠ matrix behind the published result (wm04).
3. `train_kl.sh` (16 epochs, batch 24) ≠ argparse defaults (12 epochs, batch 32).
4. `0.344` is called MAE in the abstract but written by an MSE code path in the checkpoint filename.
5. Function `ordinal_mse` returns MAE when `poly_num=1`.
6. No seed in the original training script — original result carries unquantified variance.
7. Training-time checkpointing evaluated the test set repeatedly (not selection leakage, but worth recording).
8. Split stratified on the right knee only.
9. MOST external-validation transforms present in the loader; no MOST data released.
10. Released code targets Python 2 / PyTorch ~0.4 and does not execute on a modern stack (see §3).

Items 2, 4 and 10 are, on their own, a legitimate short methods note. Do not bury them.

---

## 9. Eight-week timeline

| Week | Work | Gate to pass before continuing |
|---|---|---|
| 1 | Scaffold repo, download + checksum data, inventory, manifests, **split audit** | Test fold = 1,656; zero patient overlap across folds |
| 2 | Port ClsKL, unit-test the ordinal loss, first end-to-end run at 2 epochs | Loss matches hand computation to 1e-6; training loss decreases |
| 3 | Target A: 5 seeds, full metrics, bootstrap CIs, comparison table | Accuracy in 0.64–0.72. Outside that → debug, do not proceed |
| 4 | Target B (ordinal vs CE) — the confirmatory test | Paired comparison with CI, 5 seeds each arm |
| 5 | Targets C + D (weight matrices, architectures) | Resolve whether wm04 > wm02 |
| 6 | Target E (`auto_test`), Target F (Grad-CAM), E3 calibration | — |
| 7 | E1/E2/E4: seed variance, ordinal error decomposition, augmentation ablation | — |
| 8 | Write `replication_report.md`, clean repo, freeze environment, tag release | Someone else can clone and rerun from `make` |

**Week-3 gate matters most.** If you land far outside 0.64–0.72, something is structurally wrong — wrong weight matrix, wrong VGG variant, wrong normalisation constants, or a broken split. Fix it before spending compute on ablations.

---

## 10. Risks, stated plainly

- **Biggest risk: you cannot download the Mendeley archive.** It is ~7 GB with no registration required, but Mendeley Data has had intermittent availability. Mirror check on day one: Kaggle `shashwatwork/knee-osteoarthritis-dataset-with-severity` and `tommyngx/kneeoa`. **If you fall back to a mirror, the image counts may differ from 8,260 / 1,656 — verify before anything else, and say in the report which source you used.** A mirror with a different split invalidates comparison against the paper.
- **Second risk: your number lands well below 69.7% and you're tempted to tune.** Don't. The entire value of this project is that you report the gap honestly and diagnose it. An A-Level project that says "I got 66.2% (95% CI 63.8–68.5) where the authors reported 69.7%, and here are the three configuration ambiguities that most plausibly explain it" is worth more to an admissions reader than one claiming a perfect match.
- **Third risk: scope creep into Stage 1 detection.** The YOLOv2 build will eat two weeks. Skip it. Say you skipped it and why.
- **Not a replication of clinical validity.** You are reproducing a computational result on a single OAI-derived cohort with noisy KL labels. Nothing here shows the model is clinically usable, and the report should say so in one sentence rather than gesture at deployment.

---

## Sources

- Abstract, citation, indexing: PubMed PMID 31238184; Elsevier ScienceDirect S0895611118304956; MD Anderson Elsevier Pure record — three copies cross-checked, identical.
- Authors' code: github.com/PingjunChen/GradingKneeOA (MIT), cloned and read in full: `ClsKL/{train,test,utils,vis}`, `DetJoint/{preprocess,train,eval,yolo_v2}`.
- Dataset: Mendeley Data DOI 10.17632/56rmx5bjcr.1, contributor Pingjun Chen, University of Florida, organised from OAI.
- Third-party benchmarks of Chen et al.: OsteoHRNet (arXiv 2106.14292, Table II — accuracy 69.69%, MAE 0.344, QWK 0.8460, n_test 1656); VL-OrdinalFormer (Mathematics 14(6):963, 2026 — protocol replication, 1.3× ROI expansion, `kneeKL224`); ClinNet; Knee-xRAI.
- Full article body: **not obtained** — Elsevier paywall; PMC9531250 served a CAPTCHA interstitial. No supplementary materials listed on any record.
