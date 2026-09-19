# Handoff — Chen et al. 2019 replication

Read first: `CLAUDE.md` (ground rules), then this file. Detail: `REPLICATION_PLAN.md`, `DISCREPANCY_LOG.md`, `PORTING_NOTES.md`.
Last updated 2026-09-20, after all six Stage 4 runs. Remote: https://github.com/Aunn-A/knee-oa-replication (private).

## Current stage
Stage 4 complete: **six training runs done, nothing running.** Target B (ordinal vs cross-entropy) is next, to start on a quiet machine.

| run | matrix | seed | val peak (epoch) | test accuracy | MAE | MSE | QWK |
|---|---|---|---|---|---|---|---|
| `outputs/runs/e50a1c6e6461/0` | wm04 | 0 | 0.6610 (4) | 0.6636 [0.6395, 0.6884] | 0.3913 | 0.5048 | 0.8214 |
| `outputs/runs/e50a1c6e6461/1` | wm04 | 1 | 0.6538 (8) | 0.6793 [0.6570, 0.7017] | 0.3527 | 0.4179 | 0.8449 |
| `outputs/runs/e50a1c6e6461/2` | wm04 | 2 | 0.6574 (14) | 0.6751 [0.6504, 0.6987] | 0.3696 | 0.4601 | 0.8357 |
| `outputs/runs/61715240c972/0` | wm02 | 0 | 0.6550 (7) | 0.6878 [0.6643, 0.7114] | 0.3623 | 0.4638 | 0.8394 |
| `outputs/runs/61715240c972/1` | wm02 | 1 | 0.6743 (6) | 0.6866 [0.6612, 0.7101] | 0.3635 | 0.4662 | 0.8395 |
| `outputs/runs/61715240c972/2` | wm02 | 2 | 0.6646 (7) | 0.6793 [0.6546, 0.7041] | 0.3841 | 0.5157 | 0.8226 |

- **wm04 (the paper's configuration): 0.6727 ± 0.0081.** wm02: 0.6846 ± 0.0046. Both inside the 0.64–0.72 gate; the paper's 0.697 is about
  1.9 sigma above our wm04 mean and that gap is unexplained.
- **F4 NOT SUPPORTED and withdrawn.** wm02 vs wm04 at 3 seeds: accuracy +0.0119 [−0.0148, +0.0386], p = 0.196; MAE, MSE, QWK null. The seed-0
  claim came from one paired comparison whose CI omitted training variance. Separating the matrices would need ~29 seeds per arm.
- **D6 resolved: pooled seed sigma = 0.0066 accuracy** (first measurement for this pipeline). Matches the power analysis's assumed 0.005–0.010.
- **New F5:** that sigma exceeds the Chen→Yong margin on this benchmark (0.54 pts); none of the published papers report seed variance.
- **Two incidents** (DISCREPANCY_LOG, Run incidents): wm02 seed 1 abandoned at epoch 6 after a runaway process forced a reboot, retrained from
  scratch and reproduced its first 7 epochs exactly; wm02 seed 2 truncated at epoch 15/16 by a second reboot, evaluated on its epoch-7 selected
  checkpoint. **The machine rebooted unexpectedly twice in two days — start long runs only when it is otherwise idle.**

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
0. **Target E is DONE** (evaluation only): all four checkpoints scored on auto_test (1,526 knees, 811 patients; 130 test knees absent per D12).
   auto_test vs manual test accuracy: shipped wloss=1 0.7038 vs 0.6963 (+0.008); shipped wloss=0 0.6920 vs 0.6926 (-0.001);
   our wm04 seed 0 0.6710 vs 0.6636 (+0.007); our wm02 seed 1 0.6868 vs 0.6866 (0.000). Tables `T1_targetE_*_eval_auto.csv`.
   **No drop from automatic localisation** - see the write-up note still to be done.
1. **Target B** (NOT started, queued; pre-specified primary comparison, ANALYSIS_PLAN amendment 1): ordinal wm04 vs cross-entropy, matched seeds, `--wloss 0` for the
   CE arm. The wm04 arm above already supplies 3 seeds; only the CE arm needs running (3 runs, ~2.5 h each). Primary outcomes are the under-call
   share and MSE, both adequately powered at 3–4 seeds at the measured sigma; accuracy stays descriptive and underpowered.
2. Stage 5: `src/eval/bootstrap.py` (stratified patient-level), `src/report/compare_to_paper.py`, tables T1/T_comparison.
3. Optional: 2 more seeds per arm to firm up sigma; Target E (auto_test, 1,526 knees, D12); Target F (Grad-CAM).

## Exact next prompt
```
Read HANDOFF.md and CLAUDE.md. Nothing should be running. Start Target B: the cross-entropy arm,
3 seeds, matched to the existing wm04 runs. For each seed 0,1,2 run and then evaluate once on test:
  ./scripts_run_seed.sh needs --wloss 0 (no --matrix); add a wloss0 mode to it or call src.train.train
  directly with --wloss 0 --seed N --num_epoch 16 --batch_size 24 --device mps.
Report each seed as it finishes and commit after each. Then the paired ordinal-vs-CE comparison on the
pre-specified primary outcomes (under-call share, MSE, alpha 0.025 each), accuracy descriptively with
the underpowered statement, and per-class recall including KL1. Update F2 with our own runs: the shipped
checkpoints showed CE under-calling 2:1 while the ordinal loss was symmetric - does that hold in ours?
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
