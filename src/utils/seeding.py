"""Explicit seeding and cuDNN determinism.

Not in the authors' code: ClsKL/train/train_kl.py sets no seed and enables
cudnn.benchmark = True (line 45). Added per REPLICATION_PLAN.md section 3; see PORTING_NOTES.md.
Full bitwise determinism on GPU is still not guaranteed (some kernels have no deterministic
implementation); those emit a warning rather than an error so training can run.
"""

import os
import random

import numpy as np
import torch


def seed_everything(seed):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # must precede CUDA init
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False      # original: True (train_kl.py:45)
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def worker_init_fn(worker_id):
    """Seed numpy/random in each DataLoader worker from the torch seed PyTorch assigns it."""
    worker_seed = torch.utils.data.get_worker_info().seed % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def make_generator(seed):
    g = torch.Generator()
    g.manual_seed(seed)
    return g
