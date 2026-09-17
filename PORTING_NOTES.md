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

Stage 3 port: dataset/loader, model builder, ordinal loss, confusion-matrix metrics (P1–P11), shipped-checkpoint loading (P12), training loop (P13–P23). No training run has been started.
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

### Loading the authors' shipped checkpoints (`weights_only=False`)

| ID | Ported file | Original (file:line) | Original line | Replacement | Reason |
|---|---|---|---|---|---|
| P12 | `src/eval/load_shipped_checkpoint.py` (isolated conversion step), `src/eval/eval_shipped.py` | `utils/train_eng.py:84` (save), `utils/eval_eng.py:102` (load) | `torch.save(model.cpu(), args.best_model_path)` / `model = torch.load(args.best_model_path)` | Unpickle once with `torch.load(buf, map_location="cpu", weights_only=False)` inside `load_shipped_checkpoint.py` only, copy tensors into `src.models.build.cls_model(vgg, 19)` with `strict=True`, save a plain `state_dict`. Evaluation loads that with `weights_only=True`. | See below. |

**Why `weights_only=False` is required.** The authors pickled the whole `nn.Module` (`train_eng.py:84`) under PyTorch ~0.4, in the legacy pre-1.6 format. Rebuilding it means unpickling `torchvision.models.vgg.VGG`, `torch.nn` module classes and `torch.nn.backends.thnn._get_thnn_function_backend`. Since PyTorch 2.6, `torch.load` defaults to `weights_only=True`, whose restricted unpickler admits only tensors and primitive containers, so it cannot load this file. No other loader reads it.

**Why the source is trusted, and the guards used.**
- **Provenance:** the file is `KneeXrayData/ClsKLData/models/model_best/vgg19/vgg-19-SGD-1/9-0.677-0.696-0.475.pth` from the authors' own Mendeley release (DOI 10.17632/56rmx5bjcr.1). The archive's SHA-256 matches the hash Mendeley publishes (DISCREPANCY_LOG, Data acquisition), and it was downloaded over HTTPS. The member is read into memory from the zip; nothing is extracted to disk.
- **Static inspection before any code runs:** `pickletools` lists every global the pickle references. There are 11: `collections.OrderedDict`, `torch.FloatStorage`, `torch._utils._rebuild_tensor_v2`, `torch.nn.backends.thnn._get_thnn_function_backend`, and the `torch.nn` classes `ReLU`, `Sequential`, `Conv2d`, `Dropout`, `Linear`, `MaxPool2d` plus `torchvision.models.vgg.VGG`. None is a callable like `os.system`, `subprocess` or `builtins.eval`. The script aborts if any global falls outside this allowlist.
- **Scope:** unpickling happens in one script. The member's SHA-256 (`7516481cf64cd1bbe0f6f89de4c17b90a6fbbdf380ec6237fedb4bc990ac80f5`), the globals and the versions are recorded in `outputs/runs/shipped_vgg19_wloss1/checkpoint_provenance.json`.
- **No 2018 code is executed after unpickling:** tensors are read from the object's `_modules` / `_parameters` / `_buffers` dicts; its methods are never called.

**Equivalence of the forward pass.** The file stores the 2018 `VGG.forward` source: `features → x.view(x.size(0), -1) → classifier`. torchvision 0.29's `VGG` inserts `AdaptiveAvgPool2d((7, 7))` before flattening; on the 7×7 feature map from a 224×224 input it is the identity. The strict load matched all 38 tensors (no missing or unexpected keys), and the two forward paths gave identical outputs on random input (max |diff| = 0). Because both paths use the same loaded tensors, this shows the added pooling layer changes nothing; the tensor values themselves are guaranteed by the strict load.

**Figure library.** `matplotlib` could not be installed (pip stalled on the network), so `outputs/figures/F1_shipped_confusion_matrix.png` is drawn with Pillow.

### DEFERRED-CRITICAL (now resolved)

| ID | Status | Original (file:line) | Original line | Required fix | Must be done before |
|---|---|---|---|---|---|
| DC1 | **RESOLVED** (fixed ahead of Stage 5, not deferred). Was DEFERRED-CRITICAL. | `utils/eval_eng.py:38` (ported as `src/eval/metrics.py` `confusion_metrics`) and `utils/eval_util.py:17-18` (`ordinal_mse`, `category_num = confusion_matrix.shape[0]`) | `conf_matrix = confusion_matrix(labels_all, preds_all)` | **Applied:** new `fixed_confusion_matrix(labels, preds)` = `confusion_matrix(labels, preds, labels=[0, 1, 2, 3, 4])`. `confusion_metrics` now uses it, so the matrix is always 5×5 with row/column index equal to KL grade, and `ordinal_mse` builds a 5×5 distance matrix. `build_cof_mat` and `ordinal_mse` are unchanged. **Tests:** `test_dc1_fixed_matrix_when_a_grade_is_absent` replaces the earlier test that showed the bug; true 0 predicted 2 now counts distance 2, MSE 4/3. `test_dc1_sample_missing_kl4_entirely`: a sample with no KL4 in labels or predictions gives a 5×5 matrix with row and column 4 all zero, MAE 12/10 and MSE 28/10 matching per-image |d| and d². | Was required before Stage 5 bootstrapping, where a resample missing a grade (KL4 is 3.1% of test images) would have silently shrunk the matrix and given wrong ordinal distances. No change to results already reported: the full val and test folds contain all 5 grades, and `src/eval/eval_shipped.py` asserted a 5×5 matrix. |

### Noted but deliberately NOT changed (outside REPLICATION_PLAN §3)

- `utils/eval_eng.py:38` confusion-matrix shrinkage: see **DC1** above (resolved).
- `train/train_kl.py:30`: `--pretrained` uses `type=bool`, so any non-empty string, including `"False"`, parses as `True`. Relevant when the training CLI is ported.
- `utils/loader.py:16`: `ColorJitter(saturation=0.3, hue=0.3)` acts on RGB-replicated greyscale, where saturation and hue changes have no visible effect `[INF]`. Kept; this is the method.
- torchvision's `ColorJitter` implementation differs between the authors' version (~0.2) and 0.29. That is version drift, not a code change, and it cannot be avoided.

### Training loop port (`src/train/train.py`, `src/train/schedule.py`)

Ported from `train/train_kl.py` and `utils/train_eng.py`, `utils/torch_util.py`. Unchanged: argparse options and defaults (12 epochs / batch 32; the paper's `train_kl.sh` uses 16 / 24, D3), `SGD(lr, momentum=0.9, weight_decay)` plus the Adam/RMSprop branches, `LRScheduler` arithmetic, train-then-val phases, `outputs[0]` for tuple outputs, `CrossEntropyLoss` if `wloss == False` else `weighted_loss`, and best checkpoint chosen on `val` accuracy `>=` best (ties go to the later epoch). Tests: `tests/test_train.py` (6 tests; synthetic 224×224 images and a tiny stand-in model, no VGG-19 and no real data).

| # | Ported file | Original (file:line) | Original line | Replacement | Reason |
|---|---|---|---|---|---|
| P13 | `src/train/train.py` | `train/train_kl.py:44-45` | `import torch.backends.cudnn as cudnn` / `cudnn.benchmark = True` | `seed_everything(args.seed)` (P7) before data loading; `--seed` is **required** | Explicit seeding and cuDNN determinism; **the original had neither** (D6). Tested: the same seed reproduces `log.csv` and final weights exactly on CPU. |
| P14 | `src/train/train.py` | `utils/train_eng.py:62`; `utils/loss_util.py:20-24` | `loss = weighted_loss(outputs, labels, args)` (matrix hard-coded to wm02) | `--matrix {wm01..wm04}`, required when `--wloss` is non-zero; `weighted_loss(outputs, labels, args.matrix)` | Avoids silently training wm02 when the paper used wm04 (D2). |
| P15 | `src/train/train.py` | `train/train_kl.py:43,56`; `utils/train_eng.py:52,86` | `os.environ["CUDA_VISIBLE_DEVICES"] = str(args.cuda_id)`; `model.cuda()`; `Variable(inputs.cuda())` | `--device auto` (CUDA, else MPS, else CPU); `model.to(device)`, `inputs.to(device)`; `--cuda_id` kept but unused | Runs on this Apple-Silicon machine (MPS, no CUDA) and on CUDA hosts. `Variable` is a no-op since PyTorch 0.4 (REPLICATION_PLAN §3). |
| P16 | `src/train/train.py` | `train/train_kl.py:28-29` | `--data_dir '../../data/ClsKLData/kneeKL224'`, `--model_dir '../../data/ClsKLData/models/cmpLoss'` | `--data_dir data/interim/kneeKL224`; `--model_dir` kept but unused; `--run_root outputs/runs` | Repository layout (REPLICATION_PLAN §7). |
| P17 | `src/train/train.py` | `utils/train_eng.py:17-20` | `best_model_path = os.path.join(args.model_dir, args.best_model_name, str(args.session))`; `shutil.rmtree(best_model_path)` if it exists | `outputs/runs/<config_hash>/<seed>/`; raises `FileExistsError` if it exists; writes `config.json` (hashed args, excluding seed, paths and device) and `env.json` (versions, device, cuDNN flags, seed, the original `best_model_name`) | Never delete a previous run. One directory per configuration and seed, with package versions logged on every run (CLAUDE.md). |
| P18 | `src/train/train.py` | `utils/train_eng.py:77-86` | on a new best: `eval_test(args, model, dset_loaders, dset_size, "test")`, filename `<epoch>-<val_acc>-<test_acc>-<test_mse>.pth`, `torch.save(model.cpu(), …)`, `model.cuda()` | on a new best: `torch.save(model.state_dict(), run_dir/best.pt)` and `best.json` `{epoch, val_acc, val_loss}`. **The test set is not touched during training.** | The original scored test at every new best (D7). CLAUDE.md: test is evaluated once per frozen configuration, as a separate step. `state_dict` instead of a whole-module pickle (REPLICATION_PLAN §3; loads with `weights_only=True`). Only the selected checkpoint is kept (overwritten on each new best). Tested: train and val loaders are the only ones iterated. |
| P19 | `src/train/train.py` | `utils/train_eng.py:68-72` | `running_loss += loss.data`; `running_corrects += torch.sum(preds == labels.data)`; `running_loss.cpu().tolist()` | `running_loss += loss.item()`; `running_corrects += torch.sum(preds == labels.data).item()`; plain floats | `.tolist()` on a 0-dim tensor (REPLICATION_PLAN §3). Same arithmetic: epoch loss is still the sum of batch-mean losses divided by dataset size. |
| P20 | `src/train/train.py` | `utils/train_eng.py:7,10-12` | `from torch.autograd import Variable`; `from torch_util import LRScheduler`; `from loss_util import weighted_loss`; `from eval_eng import eval_test` | package imports; `Variable` and `eval_test` imports removed | Python 2 implicit relative imports (REPLICATION_PLAN §3); `eval_test` no longer used (P18). |
| P21 | `src/train/train.py` | `utils/train_eng.py:40,74-75,89` | per-epoch `print` only | same prints, plus `log.csv` rows: `epoch, lr, train_loss, train_acc, val_loss, val_acc, is_best, best_val_acc, seconds` | Per-epoch logging to `outputs/runs/<hash>/<seed>/log.csv` (task brief, REPLICATION_PLAN §7). |
| P22 | `src/train/train.py` | `utils/train_eng.py:15`, `train/train_kl.py:59` | `train_model(args, model, dset_loaders, dset_size)` (no return) | `train_model(args, model, dset_loaders, dset_size, run_dir, device)` returns `(best_acc, best_num_epoch)`; `main(argv)` | Run directory and device are passed explicitly; testable. |
| P23 | `src/train/schedule.py` | `utils/torch_util.py:3,11` | `import os, sys, pdb`; docstring "Decay learning rate by a factor of 0.1" | imports removed; docstring says 0.8 | No behaviour change: the code already uses 0.8 (`lr = init_lr * 0.8 ** (epoch // lr_decay_epoch)`, floor 1e-8). Tested at epochs 0/4/5/9/10/15 and the floor. |

Noted in the training port but deliberately NOT changed:
- `--pretrained type=bool` (`train_kl.py:30`): `--pretrained False` still parses as `True`. Omit the flag to keep ImageNet initialisation, which is what the paper used.
- The val phase runs with autograd enabled and calls `optimizer.zero_grad()` (`train_eng.py:54`), as in the original. This costs memory only; nothing steps.
- Epoch loss is the sum of batch means divided by N (`train_eng.py:71`), so its scale depends on batch size. It is logged as the original computes it; selection uses accuracy, not loss.
- CLI defaults remain 12 epochs and batch 32. The paper's configuration must be passed: `--num_epoch 16 --batch_size 24 --matrix wm04`.

## Environment used for the Stage 3 port

Python 3.14.6 (`.venv`, git-ignored); torch 2.14.0, torchvision 0.29.0, numpy 2.5.3, scikit-learn 1.9.1, pillow 12.3.0, pytest 9.1.1. Apple Silicon: MPS available, no CUDA. Pinned in `requirements.txt`.
