"""Compute-budget benchmark for VGG-19 training (no real training run; nothing written to outputs/runs).

Part 1 (--part steps): seconds per training step (forward + ordinal loss + backward + SGD step) and per eval step
(forward only), batch 24 of real 224x224 kneeKL224 images, on each requested device, after warm-up.
Part 2 (--part epoch): one full epoch through the ported src.train.train.train_model (data loading, all train
steps, the val pass, checkpoint save) on one device, written to a scratch run root.

Weights are randomly initialised (pretrained=False): identical compute to ImageNet initialisation, no 550 MB download.
Output: outputs/tables/T0_compute_budget.csv (appends rows).

Usage: python -m src.train.benchmark --part steps --devices cpu,mps
       python -m src.train.benchmark --part epoch --device mps --run_root <scratch dir>
"""

import argparse
import csv
import os
import time
from types import SimpleNamespace

import torch

from src.data.loader import data_load
from src.models.build import cls_model
from src.models.ordinal_loss import weighted_loss
from src.train import train as T
from src.utils.seeding import seed_everything

OUT = "outputs/tables/T0_compute_budget.csv"
FIELDS = ["measurement", "device", "value", "unit", "n", "detail"]


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def write(rows):
    new = not os.path.exists(OUT)
    with open(OUT, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        if new:
            w.writeheader()
        w.writerows(rows)


def steps(devices, n_warm, n_train, n_eval, data_dir):
    seed_everything(0)
    loaders, sizes, _ = data_load(SimpleNamespace(data_dir=data_dir, batch_size=24, seed=0))
    x, y, _ = next(iter(loaders["train"]))
    rows = []
    for name in devices:
        device = torch.device(name)
        model = cls_model(SimpleNamespace(net_type="vgg", depth="19", pretrained=False, num_class=5)).to(device)
        opt = torch.optim.SGD(model.parameters(), lr=5e-4, momentum=0.9, weight_decay=5e-4)
        xb, yb = x.to(device), y.to(device)

        def train_step():
            opt.zero_grad()
            loss = weighted_loss(model(xb), yb, "wm04")
            loss.backward()
            opt.step()

        def eval_step():
            opt.zero_grad()           # the ported val phase keeps autograd on, as the original did
            weighted_loss(model(xb), yb, "wm04")

        model.train(True)
        for _ in range(n_warm):
            train_step()
        sync(device)
        t = time.perf_counter()
        for _ in range(n_train):
            train_step()
        sync(device)
        tr = (time.perf_counter() - t) / n_train
        model.train(False)
        for _ in range(2):
            eval_step()
        sync(device)
        t = time.perf_counter()
        for _ in range(n_eval):
            eval_step()
        sync(device)
        ev = (time.perf_counter() - t) / n_eval
        n_tr_it, n_va_it = -(-sizes["train"] // 24), -(-sizes["val"] // 24)
        epoch_est = tr * n_tr_it + ev * n_va_it
        print(f"{name}: train step {tr:.3f}s, eval step {ev:.3f}s -> compute-only epoch estimate "
              f"{epoch_est/60:.1f} min ({n_tr_it} train + {n_va_it} val steps)")
        rows += [dict(measurement="train_step_seconds", device=name, value=f"{tr:.4f}", unit="s", n=n_train,
                      detail=f"batch 24, VGG-19, wm04 loss, SGD; {n_warm} warm-up steps"),
                 dict(measurement="eval_step_seconds", device=name, value=f"{ev:.4f}", unit="s", n=n_eval,
                      detail="batch 24, forward + loss, autograd on"),
                 dict(measurement="epoch_compute_only_estimate_minutes", device=name, value=f"{epoch_est/60:.2f}",
                      unit="min", n=n_tr_it + n_va_it, detail="steps x per-step time; excludes data loading and checkpoint save")]
        del model, opt, xb, yb
    write(rows)


def epoch(device_name, data_dir, run_root):
    argv = ["--seed", "0", "--matrix", "wm04", "--num_epoch", "1", "--batch_size", "24",
            "--data_dir", data_dir, "--run_root", run_root, "--device", device_name]
    args = T.set_args(argv)
    args.pretrained = False
    seed_everything(args.seed)
    device = T.pick_device(args.device)
    loaders, sizes, n = data_load(args)
    args.num_class = n
    model = cls_model(args).to(device)
    run_dir, h = T.prepare_run_dir(args)
    T.write_env(run_dir, args, device, h)
    t = time.perf_counter()
    T.train_model(args, model, loaders, sizes, run_dir, device)
    sync(device)
    total = time.perf_counter() - t
    log = list(csv.DictReader(open(os.path.join(run_dir, "log.csv"))))
    print(f"full epoch on {device_name}: {total/60:.2f} min wall (log.csv seconds={log[0]['seconds']}); "
          f"train_loss {float(log[0]['train_loss']):.4f} val_acc {float(log[0]['val_acc']):.4f}")
    write([dict(measurement="full_epoch_wall_minutes", device=device_name, value=f"{total/60:.2f}", unit="min",
                n=sizes["train"] + sizes["val"],
                detail="ported train_model: data loading (4 workers), 241 train + 35 val steps, checkpoint save; random init")])


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--part", choices=["steps", "epoch"], required=True)
    ap.add_argument("--devices", default="cpu,mps")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--data_dir", default="data/interim/kneeKL224")
    ap.add_argument("--run_root", default=None)
    ap.add_argument("--n_warm", type=int, default=3)
    ap.add_argument("--n_train", type=int, default=10)
    ap.add_argument("--n_eval", type=int, default=10)
    args = ap.parse_args()
    if args.part == "steps":
        steps(args.devices.split(","), args.n_warm, args.n_train, args.n_eval, args.data_dir)
    else:
        if not args.run_root or os.path.abspath(args.run_root).startswith(os.path.abspath("outputs/runs")):
            ap.error("--run_root must be a scratch directory outside outputs/runs")
        epoch(args.device, args.data_dir, args.run_root)


if __name__ == "__main__":
    main()
