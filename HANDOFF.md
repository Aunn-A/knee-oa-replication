# Handoff — Chen et al. 2019 replication

Read first: `CLAUDE.md` (ground rules), then this file. Detail: `REPLICATION_PLAN.md`, `DISCREPANCY_LOG.md`, `PORTING_NOTES.md`.
Last updated 2026-09-21, after the manuscript (v1.1). Remote: https://github.com/Aunn-A/knee-oa-replication (private).

## Current stage
**Stage 4 complete. Targets A, B, C (partial), E done; nothing running.** 9 training runs total, all evaluated once on test.

| arm | seeds | test accuracy | MAE | MSE | distant-error share |
|---|---|---|---|---|---|
| ordinal wm04 (`e50a1c6e6461`) | 0,1,2 | 0.6727 ± 0.0081 | 0.3712 ± 0.0194 | 0.4610 ± 0.0435 | 0.1305 ± 0.0304 |
| ordinal wm02 (`61715240c972`) | 0,1,2 | 0.6846 ± 0.0046 | 0.3700 ± 0.0122 | 0.4819 ± 0.0293 | — |
| cross-entropy (`7dd7e51fb5d2`) | 0,1,2 | 0.6834 ± 0.0110 | 0.3943 ± 0.0194 | 0.5521 ± 0.0376 | 0.2412 ± 0.0175 |

**Findings** (DISCREPANCY_LOG): F1 shipped checkpoint is not the published model · F2 **scope-limited** to the two shipped checkpoints ·
F3 KL1 recall 0.18–0.21 · F4 **withdrawn** (wm02 vs wm04 not separable) · F5 seed sigma 0.0066 vs the published ladder ·
F6 auto_test crops cost nothing, the apparent gain is subset selection · **F7 ordinal loss cuts distant errors 24.1% → 13.1%, p = 0.020,
the only powered outcome; accuracy nominally favours CE.**

**Two corrections recorded against my own work:** F4 (claimed from one seed per arm) and the under-call share as a primary outcome
(ANALYSIS_PLAN amendment 3 — needs ~132 seeds, chosen from single checkpoints).

## Done
- **Stage 0:** scaffold; authors' code pinned as submodule `external/GradingKneeOA` @ `dc19c24` (read-only).
- **Stage 1:** Mendeley archive `data/raw/KneeXrayData.zip`, SHA-256 verified. Inventory `T0_inventory.csv`: test 1,656, total 8,260.
  Shipped checkpoint audit `T0_shipped_checkpoints.csv`; sign test `T1_shipped_signtest.csv`.
- **Stage 2:** manifests `data/processed/manifests/*.csv`; split checks pass (`T0_split_checks.csv`, `T0_split_audit.csv`).
  No patient, knee or identical image crosses folds. Released folds exactly match the authors' 70/10/20 right-knee slicing.
- **Stage 3:** ported loader, model builder, ordinal loss (hand-checked, bitwise-equal to the authors' code), metrics (DC1 fixed: always 5×5),
  seeding, training loop. PORTING_NOTES P1–P23. `tests/`: 58 passing (about 8 min).
- **Shipped-checkpoint evaluation** (authors' models, not ours):
  - VGG-19 wloss=1: test accuracy 0.696, MAE 0.360, MSE 0.475, QWK 0.841. wloss=0: 0.693 / 0.370 / 0.497 / 0.829.
    Both reproduce their filenames at 3 dp.
  - Tables `T1_shipped_vgg19_eval*.csv`, `T1_shipped_error_split.csv`; figures `F1_shipped_confusion_matrix*.png`.
  - The paper's model is **not** the shipped VGG-19 (D4, case iii).

## Next
The manuscript is complete: `reports/replication_report.md` (journal form, ~500 lines, verified computationally —
32 claims checked against source tables, 0 mismatches) plus six figures in `outputs/figures/manuscript/` from
`src/report/make_figures.py`. The earlier draft was retired at v1.1; only one report exists now.

**Before submission:**
1. **Citation gaps closed** (README "Open items"): the KL1 inter-reader claim could not be sourced per-grade and was
   **weakened** to what Schiphof 2008 [14] and Gonçalves 2016 [15] support; the DenseNet-161 70.23% now cites Yong
   et al. 2022 [16] but the figure remains attributed to the OsteoHRNet table, unconfirmed against the primary text;
   reference 8 is verified as Jain et al., Multimedia Tools Appl 2024;83:6925–6942.
   **Still open, needs journal access:** confirm 70.23% in Yong et al. for this fold, and their full author list.
2. Optional: more seeds would move MSE from underpowered (needs 6) to decided; 20 seeds would settle the accuracy
   comparison. Target D and wm01/wm03 stay dropped (amendment 2).
3. Optional: `src/eval/bootstrap.py`, `src/report/figures.py` and `src/report/tables.py` are still empty
   placeholders; bootstrapping is implemented inline in the eval scripts and figures by the scripts that compute them.

## Exact next prompt
```
Read HANDOFF.md, reports/replication_report.md and CLAUDE.md. No training. With journal access, confirm
whether Yong et al. 2022 (doi:10.1007/s11042-021-10557-0) reports 70.23% accuracy on Chen's 1,656-image
test fold, and retrieve their full author list; update reference [16] and section 1.2 accordingly. If the
figure is not in the primary text, keep it attributed to the OsteoHRNet table and say so in the reference
note. Then re-run the verification script over the manuscript and report any mismatch.
```

## Discrepancy items (DISCREPANCY_LOG.md)
| # | Topic | Status |
|---|---|---|
| D1 | Paper repo name KneeAnalysis → GradingKneeOA | Verified redirect; Open (paper text not obtained) |
| D2 | Released wm02 vs published wm04 | Open: Target C at 3 seeds cannot separate the matrices (F4 withdrawn) |
| D3 | `train_kl.sh` 16/24 vs argparse 12/32 | Recorded; we use 16/24 |
| D4 | 0.344 MAE vs MSE | **Resolved (iii)**, promoted to key finding **F1**: not the shipped VGG-19's MAE (0.360) or MSE (0.475); MAE reading supported, not observable |
| D5 | `ordinal_mse(poly_num=1)` is MAE | Recorded |
| D6 | No seed in original | **Resolved**: pooled seed sigma 0.0066 accuracy measured over 6 runs |
| D7 | Test scored during original training | Recorded; our loop never touches test |
| D8 | Right-knee stratification | **Resolved** by split audit |
| D9 | MOST transforms, no MOST data | **Resolved**: 0 of 23,832 archive entries mention MOST; hooks are dead code |
| D10 | Code won't run on a modern stack | **Verified by execution** (train_eng/eval_eng fail to import; weighted_loss hits np.float). Resolved for evaluation; open for training until Target A runs |
| D11 | Checkpoints in model_best/, wm04 path absent | Answered: no released checkpoint is the published model (D4/F1). **Open**: the matrix is not recoverable and behavioural inference is inconclusive (F4) |
| D12 | auto_test `_1`/`_2` naming; 96 crops side unknown | Recorded |
| D13 | auto_test 92.15% vs recall 92.2% | Recorded ([INF], one knee short at 1 dp) |

## Environment quirks
- Python 3.14.6 in `.venv/` at repo root (git-ignored). Run `.venv/bin/python -m ...` from the repo root; `pytest.ini` sets `pythonpath=.`.
- torch 2.14.0, torchvision 0.29.0 (pinned in `requirements.txt`). Apple Silicon: **MPS available, no CUDA**.
  CPU inference of VGG-19 on 1,656 images takes about 10+ minutes.
- **No matplotlib**: pip stalls on the network for it. Figures are drawn with Pillow (`eval_shipped.draw_confusion_png`).
  pandas, scipy and pyyaml are also not installed.
- Regenerable, git-ignored artefacts. Recreate in this order:
  1. `python -m src.data.build_manifests`
  2. `python -m src.data.extract_kneekl224` (writes `data/interim/kneeKL224`)
  3. `python -m src.eval.load_shipped_checkpoint [--member … --out_dir …]` (writes `state_dict.pt`, 558 MB each)
- Push: `git -c credential.helper= -c credential.helper='!gh auth git-credential' push origin main` (gh is logged in as Aunn-A;
  plain git has no stored credential).
- Shell is zsh: no `timeout`, no `PIPESTATUS`. The full test suite takes about 8 min (`tests/test_train.py` about 6.5 min).
- Commit author email for this repo: GitHub relay address set via `git config user.email`.
- Ground rules that bite: test set once per frozen config; no metric without a CI; never edit `external/` or `data/raw/`.
