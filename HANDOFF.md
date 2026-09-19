# Handoff — Chen et al. 2019 replication

Read first: `CLAUDE.md` (ground rules), then this file. Detail: `REPLICATION_PLAN.md`, `DISCREPANCY_LOG.md`, `PORTING_NOTES.md`.
Last updated 2026-09-19, after wm04 seed 1. Remote: https://github.com/Aunn-A/knee-oa-replication (private).

## Current stage
Stage 4 in progress, **paused at the user's request (laptop shutdown)**. Nothing is running.

Completed runs (VGG-19, 16 epochs, batch 24, SGD lr 5e-4, ordinal loss; one test evaluation each):

| run | matrix | seed | val peak (epoch) | test accuracy | MAE | MSE | QWK |
|---|---|---|---|---|---|---|---|
| `outputs/runs/e50a1c6e6461/0` | wm04 | 0 | 0.6610 (4) | 0.6636 [0.6395, 0.6884] | 0.3913 | 0.5048 | 0.8214 |
| `outputs/runs/e50a1c6e6461/1` | wm04 | 1 | 0.6538 (8) | 0.6793 [0.6570, 0.7017] | 0.3527 | 0.4179 | 0.8449 |
| `outputs/runs/e50a1c6e6461/2` | wm04 | 2 | 0.6574 (14) | 0.6751 [0.6504, 0.6987] | 0.3696 | 0.4601 | 0.8357 |
| `outputs/runs/61715240c972/0` | wm02 | 0 | 0.6550 (7) | 0.6878 [0.6643, 0.7114] | 0.3623 | 0.4638 | 0.8394 |
| `outputs/runs/61715240c972/1` | wm02 | 1 | 0.6743 (6) | 0.6866 [0.6612, 0.7101] | 0.3635 | 0.4662 | 0.8395 |

**wm04 arm complete (3 seeds): mean accuracy 0.6727, SD 0.0081** (MAE 0.3712 ± 0.0194, MSE 0.4610 ± 0.0435, QWK 0.8340 ± 0.0118).
**wm02 so far (2 seeds): mean accuracy 0.6872, SD 0.0009** — far tighter than wm04's SD 0.0081 on 3 seeds.
**Still to run (1 run, about 2.5 h on MPS):** wm02 seed 2. Then the 3-seed paired
comparison, the first seed-to-seed sigma estimate, and a check of sigma against `outputs/tables/T2_power_analysis.csv`.

Key finding **F4 is PROVISIONAL**, but strengthening: both wm02 seeds (0.6878, 0.6866) sit above all three wm04 seeds
(0.6636, 0.6793, 0.6751); gap in means +0.0145 against wm04 SD 0.0081. One wm02 seed remains before F4 is decided.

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
1. Stage 4 smoke test: 2 epochs on MPS with ImageNet weights, to confirm training loss decreases (week-2 gate). Timing is already measured (see 2).
2. Decide compute. Measured (`outputs/tables/T0_compute_budget.csv`, `src/train/benchmark.py`): one full epoch on MPS 8.9 min (train step 1.50 s, eval step 0.40 s, batch 24); CPU epoch about 27.6 min (3.1x slower). So 16 epochs = 2.4 h per run on MPS; Target A 5 seeds = 11.9 h; Target B 5 seeds x 2 losses = 23.9 h (CPU: about 74 h). A CUDA host would cut this further.
3. Target A: VGG-19, wm04, 16 epochs, batch 24, seeds 0–4. Then a separate once-only test evaluation of each selected checkpoint.
4. Stage 5: `src/eval/bootstrap.py`, stratified patient-level bootstrap (reuse the `eval_shipped.py` / `error_split.py` patterns).
5. Commit `ANALYSIS_PLAN.md` BEFORE any Target A training run (plan §7).

## Exact next prompt
```
Read HANDOFF.md and CLAUDE.md. Resume Stage 4: run the three remaining runs sequentially with
./scripts_run_seed.sh (trains then evaluates once on test, ~2.5 h each):
  ./scripts_run_seed.sh wm02 2
Report each seed's headline metrics as it finishes and commit after each, so a crash loses at most one run.
After all six runs: mean and SD of test accuracy per arm, the paired 3-seed difference with CI, the
measured seed-to-seed sigma, whether that sigma matches the assumptions in T2_power_analysis.csv (rerun
power_analysis.py with --sigma set to it), and whether F4 survives 3 seeds per arm. Then update F4's
PROVISIONAL status, D2 and D11 accordingly.
```

## Discrepancy items (DISCREPANCY_LOG.md)
| # | Topic | Status |
|---|---|---|
| D1 | Paper repo name KneeAnalysis → GradingKneeOA | Verified redirect; Open (paper text not obtained) |
| D2 | Released wm02 vs published wm04 | Open (Target C); no shipped file corroborates wm04 |
| D3 | `train_kl.sh` 16/24 vs argparse 12/32 | Recorded; we use 16/24 |
| D4 | 0.344 MAE vs MSE | **Resolved (iii)**, promoted to key finding **F1**: not the shipped VGG-19's MAE (0.360) or MSE (0.475); MAE reading supported, not observable |
| D5 | `ordinal_mse(poly_num=1)` is MAE | Recorded |
| D6 | No seed in original | Open (seed variance, 5 seeds) |
| D7 | Test scored during original training | Recorded; our loop never touches test |
| D8 | Right-knee stratification | **Resolved** by split audit |
| D9 | MOST transforms, no MOST data | **Resolved**: 0 of 23,832 archive entries mention MOST; hooks are dead code |
| D10 | Code won't run on a modern stack | **Verified by execution** (train_eng/eval_eng fail to import; weighted_loss hits np.float). Resolved for evaluation; open for training until Target A runs |
| D11 | Checkpoints in model_best/, wm04 path absent | Answered: no released checkpoint is the published model (D4/F1). **Open**: which weight matrix trained the wloss=1 checkpoints (not recoverable) |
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
