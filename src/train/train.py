"""Port of ClsKL/train/train_kl.py and ClsKL/utils/train_eng.py (external/GradingKneeOA @ dc19c24).

Unchanged from the authors: argparse options and defaults; SGD(lr, momentum=0.9, weight_decay) (Adam/RMSprop
branches kept); LR schedule lr = init_lr * 0.8 ** (epoch // lr_decay_epoch), floor 1e-8, applied at the start of
each train phase; train then val phase per epoch; tuple outputs take [0]; loss = CrossEntropyLoss if wloss == 0
else the ordinal weighted_loss; epoch loss = sum of batch-mean losses / dataset size (as in the original);
best checkpoint = validation accuracy >= best so far (ties go to the later epoch).

Deviations (all in PORTING_NOTES.md, P13-P22):
- explicit --seed (required) and cuDNN determinism via src.utils.seeding; the original had neither
- --matrix required when --wloss 1 (the original silently used wm02)
- the test set is NOT evaluated during training (the original scored test at every new best, D7);
  test evaluation is a separate step on the frozen selected checkpoint
- only the selected checkpoint is saved, as a state_dict (original: whole-module pickle per new best, and
  rmtree of any existing directory); an existing run directory is refused, never deleted
- per-epoch log.csv, config.json and env.json under outputs/runs/<config_hash>/<seed>/
- device: CUDA if available, else MPS, else CPU (original: .cuda() hard-coded)
- .cpu().tolist() on 0-dim tensors -> .item(); Variable removed; relative imports -> package imports

The paper's configuration is train_kl.sh: --net_type vgg --depth 19 --num_epoch 16 --batch_size 24 (D3), with --matrix wm04 (D2).
This module does not start training on import. Usage:
  python -m src.train.train --seed 0 --matrix wm04 --num_epoch 16 --batch_size 24 --data_dir data/interim/kneeKL224
"""

import argparse
import csv
import hashlib
import json
import os
import platform
import time

import numpy as np
import torch
import torchvision
from torch import nn, optim

from src.data.loader import data_load
from src.models.build import cls_model
from src.models.ordinal_loss import weighted_loss
from src.models.weight_matrices import RAW
from src.train.schedule import LRScheduler
from src.utils.seeding import seed_everything

LOG_FIELDS = ["epoch", "lr", "train_loss", "train_acc", "val_loss", "val_acc", "is_best", "best_val_acc", "seconds"]
HASH_EXCLUDE = {"seed", "run_root", "cuda_id", "device", "model_dir", "session"}


def set_args(argv=None):
    parser = argparse.ArgumentParser(description='Pytorch Fine-Tune Resnet Training')
    parser.add_argument('--net_type',              type=str, default="vgg")
    parser.add_argument('--depth',                 type=str, default="19")
    parser.add_argument('--lr',                    type=float, default=5.0e-4)
    parser.add_argument('--lr_decay_epoch',        type=int, default=5)
    parser.add_argument('--num_epoch',             type=int, default=12)
    parser.add_argument('--batch_size',            type=int, default=32)
    parser.add_argument('--weight_decay',          type=float, default=5.0e-4)
    parser.add_argument('--data_dir',              type=str, default='data/interim/kneeKL224')
    parser.add_argument('--model_dir',             type=str, default='')  # unused; runs go to --run_root
    parser.add_argument('--pretrained',            type=bool, default=True)  # original type=bool kept (see PORTING_NOTES)
    parser.add_argument('--cuda_id',               type=int, default=0)
    parser.add_argument('--optim',                 type=str, default='SGD')
    parser.add_argument('--wloss',                 type=int, default=1)
    parser.add_argument('--session',               type=int, default=0)
    # added
    parser.add_argument('--matrix',                type=str, default=None, choices=sorted(RAW))
    parser.add_argument('--seed',                  type=int, required=True)
    parser.add_argument('--run_root',              type=str, default='outputs/runs')
    parser.add_argument('--device',                type=str, default='auto', choices=['auto', 'cuda', 'mps', 'cpu'])

    args = parser.parse_args(argv)
    if args.wloss and args.matrix is None:
        parser.error("--matrix is required when --wloss is non-zero (released code silently used wm02; paper used wm04)")
    if not args.wloss:
        args.matrix = None
    return args


def config_hash(args):
    cfg = {k: v for k, v in sorted(vars(args).items()) if k not in HASH_EXCLUDE}
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12], cfg


def pick_device(name):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def train_model(args, model, dset_loaders, dset_size, run_dir, device):
    best_acc, best_num_epoch = .0, 0
    best_model_path = os.path.join(run_dir, "best.pt")

    criterion = nn.CrossEntropyLoss()
    if args.optim == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=args.lr,
                              momentum=0.9, weight_decay=args.weight_decay)
    elif args.optim == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=args.lr,
                               weight_decay=args.weight_decay)
    elif args.optim == 'RMSprop':
        optimizer = optim.RMSprop(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay, momentum=0.9)

    print('Device:{} Initial lr:{}  Optimizer:{}  network:{}  depth:{}  num_class:{}  wloss:{}  matrix:{}'.format(
        device, args.lr, args.optim, args.net_type, args.depth, args.num_class, args.wloss, args.matrix))

    log_path = os.path.join(run_dir, "log.csv")
    with open(log_path, "w", newline="") as fh:
        csv.DictWriter(fh, fieldnames=LOG_FIELDS).writeheader()

    lr_scheduler = LRScheduler(args.lr, args.lr_decay_epoch)
    for epoch in range(args.num_epoch):
        since = time.time()
        print('Epoch {}/{}'.format(epoch, args.num_epoch))
        record = {"epoch": epoch}
        for phase in ['train', 'val']:
            if phase == 'train':
                optimizer = lr_scheduler(optimizer, epoch)
                record["lr"] = optimizer.param_groups[0]["lr"]
                model.train(True)
            else:
                model.train(False)

            running_loss, running_corrects = .0, .0

            for data in dset_loaders[phase]:
                inputs, labels, _ = data
                inputs, labels = inputs.to(device), labels.to(device)

                optimizer.zero_grad()
                outputs = model(inputs)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                _, preds = torch.max(outputs.data, 1)
                if args.wloss == False:
                    loss = criterion(outputs, labels)
                else:
                    loss = weighted_loss(outputs, labels, args.matrix)

                if phase == 'train':
                    loss.backward()
                    optimizer.step()

                running_loss += loss.item()
                running_corrects += torch.sum(preds == labels.data).item()

            epoch_loss = 1.0*running_loss/dset_size[phase]
            epoch_acc = 1.0*running_corrects/dset_size[phase]
            elapse_time = time.time() - since
            print("In {}, Number case:{} Loss:{:.4f} Acc:{:.4f} Time:{}".format(
                 phase, dset_size[phase], epoch_loss, epoch_acc, elapse_time))
            record[f"{phase}_loss"], record[f"{phase}_acc"] = epoch_loss, epoch_acc

            if phase == "val" and epoch_acc >= best_acc:
                best_acc = epoch_acc
                best_num_epoch = epoch
                torch.save(model.state_dict(), best_model_path)
                with open(os.path.join(run_dir, "best.json"), "w") as fh:
                    json.dump({"epoch": epoch, "val_acc": epoch_acc, "val_loss": epoch_loss}, fh, indent=2)
                record["is_best"] = True
            elif phase == "val":
                record["is_best"] = False

        record["best_val_acc"] = best_acc
        record["seconds"] = round(time.time() - since, 2)
        with open(log_path, "a", newline="") as fh:
            csv.DictWriter(fh, fieldnames=LOG_FIELDS).writerow(record)

    print('='*80)
    print('Validation best_acc: {}  best_num_epoch: {}'.format(best_acc, best_num_epoch))
    return best_acc, best_num_epoch


def prepare_run_dir(args):
    h, cfg = config_hash(args)
    run_dir = os.path.join(args.run_root, h, str(args.seed))
    if os.path.exists(run_dir):
        raise FileExistsError(f"{run_dir} exists; refusing to overwrite a previous run")
    os.makedirs(run_dir)
    with open(os.path.join(args.run_root, h, "config.json"), "w") as fh:
        json.dump(cfg, fh, indent=2, sort_keys=True)
    return run_dir, h


def write_env(run_dir, args, device, h):
    env = dict(python=platform.python_version(), torch=torch.__version__, torchvision=torchvision.__version__,
               numpy=np.__version__, device=str(device), cudnn_deterministic=torch.backends.cudnn.deterministic,
               cudnn_benchmark=torch.backends.cudnn.benchmark, seed=args.seed, config_hash=h,
               best_model_name='{}-{}-{}-{}'.format(args.net_type, args.depth, args.optim, args.wloss))
    with open(os.path.join(run_dir, "env.json"), "w") as fh:
        json.dump(env, fh, indent=2)


def main(argv=None):
    print('--Phase 0: Argument settings--')
    args = set_args(argv)
    seed_everything(args.seed)   # original: cudnn.benchmark = True, no seed (train_kl.py:44-45)
    device = pick_device(args.device)

    print('--Phase 1: Data prepration--')
    dset_loaders, dset_size, num_class = data_load(args)
    args.num_class = num_class

    print('--Phase 2: Model setup--')
    model = cls_model(args)
    model.to(device)

    run_dir, h = prepare_run_dir(args)
    write_env(run_dir, args, device, h)
    print(f'Run directory: {run_dir}')

    print('--Phase 3: Model training--')
    return train_model(args, model, dset_loaders, dset_size, run_dir, device)


if __name__ == '__main__':
    main()
