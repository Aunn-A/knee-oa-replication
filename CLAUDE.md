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
