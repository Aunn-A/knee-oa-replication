"""Tests for src/train/schedule.py and src/train/train.py. Synthetic data and a tiny stand-in model only;
no training run on the real dataset or with VGG-19."""

from types import SimpleNamespace

import csv
import json
import numpy as np
import pytest
import torch
from PIL import Image

from src.data.loader import data_load
from src.train import train as T
from src.train.schedule import LRScheduler
from src.utils.seeding import seed_everything


def test_lr_schedule_values_and_floor():
    p = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.SGD([p], lr=1.0)
    s = LRScheduler(5e-4, 5)
    for epoch, expected in [(0, 5e-4), (4, 5e-4), (5, 4e-4), (9, 4e-4), (10, 3.2e-4), (15, 2.56e-4)]:
        s(opt, epoch)
        assert opt.param_groups[0]["lr"] == pytest.approx(expected, rel=1e-12)
    LRScheduler(5e-4, 1)(opt, 1000)
    assert opt.param_groups[0]["lr"] == 1e-8


def test_matrix_required_for_ordinal_loss_and_seed_required():
    with pytest.raises(SystemExit):
        T.set_args(["--seed", "0"])                     # wloss defaults to 1, no matrix
    with pytest.raises(SystemExit):
        T.set_args(["--matrix", "wm04"])                # no seed
    a = T.set_args(["--seed", "0", "--wloss", "0"])
    assert a.matrix is None
    b = T.set_args(["--seed", "0", "--matrix", "wm04", "--num_epoch", "16", "--batch_size", "24"])
    assert (b.lr, b.lr_decay_epoch, b.weight_decay, b.optim, b.net_type, b.depth) == (5e-4, 5, 5e-4, "SGD", "vgg", "19")


def test_config_hash_ignores_seed_and_location():
    a = T.set_args(["--seed", "0", "--matrix", "wm04"])
    b = T.set_args(["--seed", "3", "--matrix", "wm04", "--run_root", "elsewhere"])
    c = T.set_args(["--seed", "0", "--matrix", "wm02"])
    assert T.config_hash(a)[0] == T.config_hash(b)[0] != T.config_hash(c)[0]


@pytest.fixture
def tiny_data(tmp_path):
    rng = np.random.default_rng(0)
    for split in ["train", "val", "test", "auto_test"]:
        for g in "01234":
            d = tmp_path / "kl" / split / g
            d.mkdir(parents=True)
            for i in range(2):
                Image.fromarray(rng.integers(0, 256, (224, 224), dtype=np.uint8), mode="L").save(d / f"9{g}{i}000{i}L.png")
    return tmp_path


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = torch.nn.AdaptiveAvgPool2d(4)
        self.fc = torch.nn.Linear(48, 5)

    def forward(self, x):
        return self.fc(self.pool(x).flatten(1))


def run_tiny(tiny_data, seed, wloss=1):
    argv = ["--seed", str(seed), "--num_epoch", "3", "--batch_size", "4", "--lr_decay_epoch", "1",
            "--data_dir", str(tiny_data / "kl"), "--run_root", str(tiny_data / "runs"), "--device", "cpu",
            "--wloss", str(wloss)] + (["--matrix", "wm04"] if wloss else [])
    args = T.set_args(argv)
    seed_everything(args.seed)
    loaders, sizes, n = data_load(args)
    args.num_class = n
    model = Tiny()
    run_dir, h = T.prepare_run_dir(args)
    T.write_env(run_dir, args, torch.device("cpu"), h)
    best = T.train_model(args, model, loaders, sizes, run_dir, torch.device("cpu"))
    return run_dir, best, model


def test_train_loop_logs_selects_best_and_never_touches_test(tiny_data, monkeypatch):
    seen_phases = []
    real_iter = torch.utils.data.DataLoader.__iter__
    monkeypatch.setattr(torch.utils.data.DataLoader, "__iter__",
                        lambda self: (seen_phases.append(self.dataset.root.split("/")[-1]), real_iter(self))[1])
    run_dir, (best_acc, best_epoch), _ = run_tiny(tiny_data, seed=0)
    assert set(seen_phases) == {"train", "val"}                       # test/auto_test never iterated
    rows = list(csv.DictReader(open(f"{run_dir}/log.csv")))
    assert [int(r["epoch"]) for r in rows] == [0, 1, 2]
    assert [float(r["lr"]) for r in rows] == pytest.approx([5e-4, 4e-4, 3.2e-4])
    val = [float(r["val_acc"]) for r in rows]
    assert best_acc == max(val) and best_epoch == max(i for i, v in enumerate(val) if v == max(val))  # ties -> later epoch
    meta = json.load(open(f"{run_dir}/best.json"))
    assert meta["epoch"] == best_epoch
    sd = torch.load(f"{run_dir}/best.pt", weights_only=True)
    assert set(sd) == {"fc.weight", "fc.bias"}
    env = json.load(open(f"{run_dir}/env.json"))
    assert env["seed"] == 0 and env["cudnn_deterministic"] is True and env["cudnn_benchmark"] is False


def test_same_seed_reproduces_log_and_existing_run_dir_refused(tiny_data):
    r1, _, m1 = run_tiny(tiny_data, seed=5)
    with pytest.raises(FileExistsError):
        run_tiny(tiny_data, seed=5)
    import shutil
    log1 = open(f"{r1}/log.csv").read()
    w1 = {k: v.clone() for k, v in m1.state_dict().items()}
    shutil.move(r1, r1 + "_first")
    r2, _, m2 = run_tiny(tiny_data, seed=5)
    strip = lambda s: [l.rsplit(",", 1)[0] for l in s.splitlines()]   # drop the wall-clock seconds column
    assert strip(open(f"{r2}/log.csv").read()) == strip(log1)
    assert all(torch.equal(w1[k], v) for k, v in m2.state_dict().items())


def test_cross_entropy_branch(tiny_data):
    run_dir, _, _ = run_tiny(tiny_data, seed=1, wloss=0)
    assert json.load(open(f"{run_dir}/env.json"))["best_model_name"] == "vgg-19-SGD-0"
