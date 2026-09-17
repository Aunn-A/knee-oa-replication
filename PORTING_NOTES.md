# Porting Notes

Every deviation from the authors' code is logged here as: file, original line, replacement, reason.

## Pinned upstream reference

| Field | Value |
|---|---|
| Repository | https://github.com/PingjunChen/GradingKneeOA |
| Location | `external/GradingKneeOA` (git submodule, read-only) |
| Pinned commit | `dc19c2462111c3c5b27066e738fc11ddf57a6407` |
| Commit date | 2022-02-08 22:59:57 -0600 |
| Commit subject | Update README.md |
| Pinned on | 2026-09-16 (was upstream `HEAD` at clone time) |

To restore the exact reference: `git submodule update --init external/GradingKneeOA`.

## Changes

Stage 3 port (Stage 3a: dataset/loader, model builder, ordinal loss, confusion-matrix metrics). No training code yet.
Paths on the left are under `external/GradingKneeOA/ClsKL/`. Verified by `tests/` (51 tests, all passing).

| # | Ported file | Original (file:line) | Original line | Replacement | Reason |
|---|---|---|---|---|---|
| P1 | `src/models/weight_matrices.py` | `utils/loss_util.py:17,24,31,38` | `dtype=np.float` | `dtype=float` | `np.float` removed in NumPy ≥ 1.24 (REPLICATION_PLAN §3). Same float64 dtype. |
| P2 | `src/models/weight_matrices.py`, `src/models/ordinal_loss.py` | `utils/loss_util.py:11-44` | Matrix chosen by commenting blocks in and out inside nested `set_weights()`; wm02 active | `RAW` dict holding wm01–wm04 as written, `adjusted_weights(name)` doing the same `+ 1.0` then `np.fill_diagonal(…, 0)`; `weighted_loss(outputs, labels, matrix)` takes the name as a **required** argument | The released default silently trains wm02 while the published model used wm04 (DISCREPANCY_LOG D2). Selection only; arithmetic unchanged. `tests/test_ordinal_loss.py` checks the matrices against the authors' file text, and checks the loss is bitwise-equal (float32) to a line-by-line reference for all four matrices. |
| P3 | `src/models/ordinal_loss.py` | `utils/loss_util.py:7` | `def weighted_loss(outputs, labels, args):` | `def weighted_loss(outputs, labels, matrix):` | `args` was unused in the body; see P2. |
| P4 | `src/models/ordinal_loss.py` | `utils/loss_util.py:51-52` | `class_hot = torch.from_numpy(class_hot)` / `class_hot = torch.autograd.Variable(class_hot).cuda()` | `class_hot = torch.from_numpy(class_hot).to(outputs.device)` | `Variable` is a no-op since PyTorch 0.4; hard-coded `.cuda()` blocks CPU/MPS debugging (REPLICATION_PLAN §3). |
| P5 | `src/models/build.py` | `utils/model.py:12,14,16,18,20,29,31,33,35,47,49,51,60` | `models.<arch>(pretrained = args.pretrained)` | `models.<arch>(weights=_weights(models.<Arch>_Weights, args.pretrained))`, i.e. `IMAGENET1K_V1` or `None` | `pretrained=` is deprecated (REPLICATION_PLAN §3). `IMAGENET1K_V1` is what `pretrained=True` always loaded; it is named explicitly because resnet50/101/152 now also have V2. Tested without downloading weights. |
| P6 | `src/data/loader.py` | `utils/loader.py:43-44` | `DataLoader(dsets[x], batch_size=args.batch_size, shuffle=(x=='train'), num_workers=4)` | same, plus `generator=make_generator(args.seed), worker_init_fn=worker_init_fn` | Explicit seeding; the original had none (D6). Adds required `args.seed`. Shuffle order and ColorJitter draws are now reproducible (tested). |
| P7 | `src/utils/seeding.py` (new) | `train/train_kl.py:44-45` | `import torch.backends.cudnn as cudnn` / `cudnn.benchmark = True`; no seed anywhere | `seed_everything(seed)`: seeds `random`, `numpy`, `torch`, CUDA; `cudnn.benchmark = False`; `cudnn.deterministic = True`; `torch.use_deterministic_algorithms(True, warn_only=True)`; sets `CUBLAS_WORKSPACE_CONFIG` | Seeding and cuDNN determinism (REPLICATION_PLAN §3, task brief). **The original had neither.** `warn_only=True` because some GPU kernels have no deterministic version; bitwise GPU determinism is not guaranteed. Not yet called by a training script. |
| P8 | `src/data/loader.py` | `utils/loader.py:7` | `from .knee_sets import ImageFolder` | `from src.data.knee_sets import ImageFolder` | Package layout. (This import was already explicit-relative, so not a Python 2 fix.) |
| P9 | `src/eval/metrics.py` | `utils/eval_eng.py:38-42` (inside `eval_test`) | `conf_matrix = confusion_matrix(labels_all, preds_all)` … `return acc, mse` | `confusion_metrics(labels_all, preds_all)` with the same four lines | Only the metric lines are ported now; the forward loop of `eval_test` (with `Variable`/`.cuda()`) comes with the evaluation engine. |
| P10 | `src/eval/metrics.py` | `utils/eval_eng.py:8-12,15-17` | `import deepdish as dd`, `import cv2`, `matplotlib`, `layer_util`, `grad_cam` imports | not carried over | `deepdish` is unmaintained and unused on these code paths (REPLICATION_PLAN §3); the others belong to visualisation code not ported here. |
| P11 | `src/eval/metrics.py`, `src/data/loader.py`, `src/data/knee_sets.py`, `src/models/build.py` | `eval_util.py:1,3`; `loader.py:1,3,13`; `knee_sets.py:1,3,7`; `model.py:1,3` | `# -*- coding: utf-8 -*-`; `import os, sys, pdb` (unused `sys`, `pdb`; duplicate `import os`); commented `# phases = [...]` | module docstrings; unused imports and the dead comment removed | No behaviour change. |

`src/eval/metrics.py`'s `build_cof_mat` and `ordinal_mse` (`utils/eval_util.py:6-23`) and `src/data/knee_sets.py`'s `ImageFolder` and helpers (`utils/knee_sets.py:10-125`) are otherwise verbatim.

### Noted but deliberately NOT changed (outside REPLICATION_PLAN §3)

- `utils/eval_eng.py:38`: `confusion_matrix(labels_all, preds_all)` has no `labels=[0,1,2,3,4]`. If a grade is absent from both labels and predictions, the matrix shrinks and `ordinal_mse` uses wrong distances (e.g. true 0 predicted 2 counts as distance 1). `tests/test_metrics.py` demonstrates this. It has no effect on the real folds, which contain all 5 grades, but matters for small subsets (e.g. bootstrap resamples, Stage 5).
- `train/train_kl.py:30`: `--pretrained` uses `type=bool`, so any non-empty string, including `"False"`, parses as `True`. Relevant when the training CLI is ported.
- `utils/loader.py:16`: `ColorJitter(saturation=0.3, hue=0.3)` acts on RGB-replicated greyscale, where saturation and hue changes have no visible effect `[INF]`. Kept; this is the method.
- torchvision's `ColorJitter` implementation differs between the authors' version (~0.2) and 0.29. That is version drift, not a code change, and it cannot be avoided.

### Deferred to the training-engine port (not yet ported)

`utils/train_eng.py:10-12` implicit relative imports (Python 2); `:7,52` `Variable`; `:71-72` `.cpu().tolist()` on 0-dim tensors → `.item()`; `:84` `torch.save(model.cpu(), …)` whole-module pickle → `state_dict()`; `utils/torch_util.py` `LRScheduler`; wiring `seed_everything` into `train/train_kl.py`.

## Environment used for the Stage 3 port

Python 3.14.6 (`.venv`, git-ignored); torch 2.14.0, torchvision 0.29.0, numpy 2.5.3, scikit-learn 1.9.1, pillow 12.3.0, pytest 9.1.1. Apple Silicon: MPS available, no CUDA. Pinned in `requirements.txt`.
