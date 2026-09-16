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
| D2 | Released default loss matrix (wm02) ≠ matrix behind the published result (wm04). | `[CODE]` | `ClsKL/utils/loss_util.py:20-24` (wm02 uncommented, active); `:34-38` (wm04 commented out). `ClsKL/test/test_kl.sh:6-7` loads `models/model_matrix/wm04/0.697-0.344.pth`. | Verified; Open (Target C tests whether wm04 actually beats wm02) |
| D3 | `train_kl.sh` (16 epochs, batch 24) ≠ argparse defaults (12 epochs, batch 32). | `[CODE]` | `ClsKL/train/train_kl.py:25` (`--num_epoch` default 12), `:26` (`--batch_size` default 32); `ClsKL/train/train_kl.sh:3` (`--batch_size 24`), `:7` (`--num_epoch 16`). | Verified; Recorded (we follow `train_kl.sh`: 16 epochs, batch 24) |
| D4 | `0.344` is called MAE in the abstract but written by an MSE code path in the checkpoint filename. | `[ABS]` for "MAE 0.344"; `[CODE]` for the filename path | `ClsKL/utils/train_eng.py:81-84` builds `<epoch>-<val_acc>-<test_acc>-<test_mse>.pth` from `eval_test`; `ClsKL/utils/eval_eng.py:40` calls `ordinal_mse(conf_matrix)` with default `poly_num=2` (squared error). By contrast `eval_eng.py:136` prints `ABE` with `poly_num=1`. | Verified; Open (compute MAE and MSE from our confusion matrices side by side, Stage 5) |
| D5 | Function `ordinal_mse` returns MAE when `poly_num=1`. | `[CODE]` | `ClsKL/utils/eval_util.py:11` (weight `\|i-j\|^poly_num`), `:16` (default `poly_num=2`), `:21` (sum of weighted confusion matrix / n). | Verified; Recorded (naming trap, noted in CLAUDE.md) |
| D6 | No seed in the original training script — original result carries unquantified variance. | `[CODE]` | `ClsKL/train/train_kl.py:1-63`: no `torch`/`numpy`/`random` seed set; `:45` sets `cudnn.benchmark = True` (further non-determinism). No `seed` anywhere under `ClsKL/`; the only seeds in the repo are in `DetJoint/` (`preprocess/split_train_val_test.py:73`, `preprocess/save_det_h5.py:106`, `train/train_knee.py:44`). | Verified; Open (quantify seed variance, E1 / 5 seeds per config) |
| D7 | Training-time checkpointing evaluated the test set repeatedly (not selection leakage, but worth recording). | `[CODE]` | `ClsKL/utils/train_eng.py:77-85`: whenever `val` accuracy `>=` best so far (ties included), `eval_test(..., "test")` runs and the test score is written into the checkpoint filename. Selection itself uses validation accuracy only. | Verified; Recorded (our pipeline evaluates test once per frozen config) |
| D8 | Split stratified on the right knee only. | `[CODE]`; `[INF]` that the shipped `kneeKL224` folds inherit this split | `DetJoint/preprocess/split_train_val_test.py:26-29` (skips keys ending `L`, bins patient by `R` grade); `:32` shuffle within bin; `:48-57` 70/10/20 slices; `:62-67` both knees copied to the same fold; `:73` `np.random.seed(1234)`. | Verified (in code); Open (realised per-fold KL distribution and patient overlap, Stage 2 `T0_split_audit.csv`) |
| D9 | MOST external-validation transforms present in the loader; no MOST data released. | `[CODE]`; `[DATA]` for absence of MOST | `ClsKL/utils/loader.py:32-39` defines `most_test` / `most_auto_test` transforms, but `:12` `phases` excludes them. `DetJoint/yolo_v2/datasets/knee.py:15` accepts mode `"most"`. | Verified (code); Open (confirm no MOST folders in the Mendeley archive, Stage 1 inventory) |
| D10 | Released code targets Python 2 / PyTorch ~0.4 and does not execute on a modern stack (see REPLICATION_PLAN.md §3). | `[CODE]`; `[INF]` for the exact original versions | `ClsKL/utils/train_eng.py:10-12` (implicit relative imports, Python 2 only), `:7,52` (`Variable`), `:71-72` (`.cpu().tolist()` on 0-dim tensor), `:84` (`torch.save(model.cpu(), ...)` whole-module pickle); `ClsKL/utils/eval_eng.py:8` (`import deepdish`); `ClsKL/utils/loss_util.py:24` (`np.float`, removed in NumPy ≥1.24), `:52` (hard-coded `.cuda()`); `ClsKL/utils/model.py:31` (`vgg19(pretrained=...)`). | Verified (in code); Open (not yet executed; each fix logged in PORTING_NOTES.md during Stage 3) |

## Notes arising while verifying (not yet numbered items)

- wm04 is asymmetric only in the KL0/KL1 pair: `W[0][1] = 3`, `W[1][0] = 4` (`loss_util.py:34-35`); every other off-diagonal pair is symmetric. `[CODE]`
- The repo README says the Mendeley archive also ships the "best models" (`README.md:15`). If `wm04/0.697-0.344.pth` is present, it can be evaluated directly as a check independent of retraining. `[CODE]`, to confirm at Stage 1.
