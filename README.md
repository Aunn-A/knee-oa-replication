# Replication of Chen et al. (2019), knee OA severity grading with an ordinal loss

An independent replication of the grading stage of:

> Chen P., Gao L., Shi X., Allen K., Yang L. **Fully automatic knee osteoarthritis severity grading using deep neural
> networks with a novel ordinal loss.** *Computerized Medical Imaging and Graphics* 75:84–92, 2019.
> DOI [10.1016/j.compmedimag.2019.06.002](https://doi.org/10.1016/j.compmedimag.2019.06.002)

The paper grades knee radiographs on the 5-point Kellgren–Lawrence scale and argues that a distance-weighted
**ordinal loss** beats categorical cross-entropy, reporting 69.7% accuracy and 0.344 MAE on a 1,656-image test set.
This repository reproduces that grading stage from the authors' released code and data: nine training runs of VGG-19
(three seeds each for the ordinal loss under two weight matrices, and for cross-entropy), plus evaluations of the two
checkpoints the authors ship.

**Read first:** [`reports/replication_report.md`](reports/replication_report.md) — the manuscript (journal form; the
only report in this repository, with its six figures in `outputs/figures/manuscript/`).
**Every discrepancy and finding:** [`DISCREPANCY_LOG.md`](DISCREPANCY_LOG.md) — D1–D13 and F1–F9, with evidence tiers.
**Every deviation from the authors' code:** [`PORTING_NOTES.md`](PORTING_NOTES.md) — P1–P23, original line and replacement.

## Headline findings

1. **The published accuracy is approximately but not exactly reproduced.** Our runs of the paper's configuration give
   0.6727 ± 0.0081 against the reported 0.697, which falls outside our across-seed interval; the reported MAE (0.344)
   and third-party QWK (0.846) fall inside ours. (`T_comparison.csv`, report §3.2)
2. **The ordinal loss works — on error magnitude, not accuracy.** It cuts errors of two grades or more from 24.1% to
   13.1% of all errors (p = 0.020, the only adequately powered outcome at three seeds). On accuracy the point
   estimate nominally favours cross-entropy and the comparison would need ~20 seeds per arm to resolve. The paper
   reports its contribution in a metric that cannot show it. (report §3.3, F7)
3. **The released checkpoints do not correspond to the published numbers.** The shipped VGG-19 reproduces the metrics
   in its own filename exactly (accuracy 0.696, MSE 0.475) but has MAE 0.360; the paper's 0.344 is neither its MAE
   nor its MSE, and the checkpoint the authors' test script loads is absent from the archive. The published numbers
   therefore cannot be verified from the release — which is not a claim that they are wrong. (report §3.1, F1)
4. **Run-to-run variance exceeds the margins being published on this benchmark.** σ = 0.0083 accuracy over nine runs.
   The gap between the first two published entries on this test set (69.69% → 70.23%) is below one σ, and none of
   those papers reports repeated runs or intervals. (report §3.4, F5)
5. **Every model fails at KL1, and automation costs coverage rather than accuracy.** KL1 recall runs 0.125–0.389
   across all eleven models evaluated, invisible behind a ~70% aggregate. On the detector's automatic crops, grading
   is no worse than on manual crops, but 7.9% of knees get no prediction at all and are disproportionately the hard
   ones. (report §3.5–3.6, F3, F6)

Two of our own intermediate findings were **withdrawn (F4)** or **demoted (the under-call share)** by further
evidence; both are reported in Results rather than quietly dropped. Two verification passes on the manuscript itself
(§2.7) found and fixed three factual errors and five overclaims, then four further sites where a corrected number had
survived in text that restated it.

## Reproducing from scratch

### 1. Clone, with the authors' code

```bash
git clone https://github.com/Aunn-A/knee-oa-replication && cd knee-oa-replication
git submodule update --init    # external/GradingKneeOA, pinned at dc19c2462111c3c5b27066e738fc11ddf57a6407, read-only
```

### 2. Environment

Python 3.14.6; torch 2.14.0, torchvision 0.29.0, numpy 2.5.3, scipy 1.18.1, scikit-learn 1.9.1, Pillow 12.3.0,
pytest 9.1.1 — pinned in `requirements.txt` and recorded per run in `env.json`.

```bash
make setup      # creates .venv and installs the pinned versions
make test       # 58 tests, ~8 min
```

Runs were done on Apple Silicon (MPS, no CUDA). Any device works; `--device {cuda|mps|cpu}` selects it. Figures use
Pillow because matplotlib could not be installed on the machine used here.

### 3. Data

Mendeley Data DOI [10.17632/56rmx5bjcr.1](https://doi.org/10.17632/56rmx5bjcr.1), file `KneeXrayData.zip`,
7,171,571,746 bytes.

```bash
curl -L -o data/raw/KneeXrayData.zip \
  'https://data.mendeley.com/public-files/datasets/56rmx5bjcr/files/205a9a5d-5de5-4f06-8f63-e430ed23ca44/file_downloaded'
shasum -a 256 data/raw/KneeXrayData.zip
# 3b4b93b3a3e2e2f059684f5d2b8bbd05aa7776d0199365fc6db51b93dc667505
```

`data/raw/` is read-only throughout. `make data` writes the working copy to `data/interim/`.

### 4. Run order

```bash
make data          # inventory, manifests, split audit (raises on any leakage), extract kneeKL224
make checkpoints   # convert the two shipped .pth files to state_dicts (unpickles legacy checkpoints; see PORTING_NOTES P12)
make train MATRIX=wm04 SEED=0    # one run, 16 epochs, ~2.5 h on MPS; then evaluates once on test
                                 # MATRIX ∈ {wm04, wm02, ce}; SEED ∈ {0,1,2} reproduces the nine runs
make report        # every analysis table plus the comparison against the paper
```

**`make report` needs neither the archive nor a GPU.** Every run's `predictions_test.csv`, `predictions_val.csv`,
`log.csv`, `config.json` and `env.json` are committed, so all nine analysis tables rebuild from the repository alone
— byte-identically, which is how the report's numbers were verified.

Two analyses need the extracted images as well as the predictions: `src/eval/eval_shipped.py` (scoring a checkpoint)
and `src/eval/gradcam.py` (attention maps). Both also need the 558 MB checkpoints, which are **not** versioned;
regenerate them with `make checkpoints` for the shipped models, or by retraining for ours.

## Layout

| Path | What |
|---|---|
| `reports/replication_report.md` | the report |
| `DISCREPANCY_LOG.md` | D1–D13, F1–F9, data provenance, run incidents |
| `PORTING_NOTES.md` | P1–P23, every deviation from the authors' code |
| `ANALYSIS_PLAN.md` | pre-registered, with three dated amendments |
| `src/data/` | inventory, manifests, split verification, extraction, dataset and loader |
| `src/models/` | VGG builder, ordinal loss, the four weight matrices |
| `src/train/` | training loop, LR schedule, compute benchmark |
| `src/eval/` | evaluation, metrics, error structure, calibration, Grad-CAM, power analysis |
| `src/report/compare_to_paper.py` | `T_comparison.csv` |
| `src/report/make_figures.py` | manuscript figures 1–6 |
| `outputs/tables/`, `outputs/figures/` | all results, committed |
| `outputs/figures/manuscript/` | the six manuscript figures (`src/report/make_figures.py`) |
| `outputs/runs/` | per-run logs, configs, environments and predictions (checkpoints excluded) |
| `external/GradingKneeOA` | the authors' code, pinned submodule, never modified |
| `tests/` | 58 tests, including a hand-computed check of the ordinal loss |

Not implemented, despite appearing in the original plan's layout: `src/eval/bootstrap.py`, `src/report/figures.py`,
`src/report/tables.py` are empty placeholders. Bootstrapping is implemented inline in the evaluation scripts, and
figures are produced by the scripts that compute them.

## Scope

Reproduced: the grading stage (Targets A, B, E, F; Target C partially). **Not attempted:** the YOLOv2 joint-detection
stage, the architecture comparison (Target D), the wm01/wm03 weight matrices, and external validation on MOST, which
is absent from the release. Each omission, and why, is in report §2.2 and `ANALYSIS_PLAN.md` amendment 2.

## Open items before submission

The two citation gaps flagged at v1.1 are closed, one by citation and one by weakening:

1. **KL1 inter-reader agreement** — the claim that KL1 has the lowest agreement of the five grades **could not be
   sourced** to a primary study reporting agreement grade by grade, so it was **weakened**. The manuscript now says
   only what Schiphof et al. (2008) and Gonçalves et al. (2016) support: the KL wordings differ between cohorts,
   reproducibility across them is poor, and disagreement concentrates at the "doubtful versus definite" boundary. It
   states explicitly that we cannot quantify how much of the KL1 failure is label noise.
2. **DenseNet-161 70.23%** — the primary paper is now cited (Yong et al., *Multimedia Tools and Applications*
   2022;81:41497–41509). **The figure is still attributed to the OsteoHRNet comparison table**, not confirmed against
   the primary text, which we could not obtain.
3. **Reference 8 verified** — the preprint was published as Jain RK, Sharma PK, Gaj S, Sur A, Ghosh P,
   *Multimedia Tools and Applications* 2024;83:6925–6942, doi:10.1007/s11042-023-15484-w.

Still open for a submitting author with journal access: confirm that Yong et al. report 70.23% for this test fold,
and obtain their full author list (we could retrieve only the first two authors).

The authors' code is MIT-licensed and their dataset is public; this replication is independent and unaffiliated.
Nothing here evaluates clinical utility.
