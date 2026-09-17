"""Metadata-only audit of the .pth checkpoints shipped in the Mendeley archive.

Checkpoint paths are read from the zip's central directory and parsed as strings.
No .pth member is opened, read, extracted or loaded.

Naming authority (external/GradingKneeOA @ dc19c24):
    ClsKL/train/train_kl.py:47   best_model_name = '{net_type}-{depth}-{optim}-{wloss}'
    ClsKL/train/train_kl.py:29   default --model_dir '../../data/ClsKLData/models/cmpLoss'
    ClsKL/utils/train_eng.py:17  best_model_path = join(model_dir, best_model_name, str(session))
    ClsKL/utils/train_eng.py:80  val_metric_str  = str(epoch).zfill(2) + '-' + str(round(best_acc, 3))
    ClsKL/utils/train_eng.py:82  test_metric_str = '-' + str(round(test_acc, 3)) + '-' + str(round(test_mse, 3)) + '.pth'
    ClsKL/utils/train_eng.py:83  file name       = val_metric_str + test_metric_str
    ClsKL/utils/train_eng.py:59-62  wloss == False -> CrossEntropyLoss, else weighted_loss
    ClsKL/utils/eval_eng.py:40   test_mse = ordinal_mse(conf_matrix)  (default poly_num=2, squared error)

Output: outputs/tables/T0_shipped_checkpoints.csv
Usage:  python -m src.data.audit_checkpoints [--zip data/raw/KneeXrayData.zip]
"""

import argparse
import csv
import os
import re
import zipfile
from collections import defaultdict
from pathlib import PurePosixPath

# train_kl.py:47 -> '{net_type}-{depth}-{optim}-{wloss}'; model.py:10-60 gives the valid depth strings
NAME_RE = re.compile(r"^(?P<net_type>resnet|vgg|densenet|inception)-(?P<depth>[0-9a-z]+)-"
                     r"(?P<optim>SGD|Adam|RMSprop)-(?P<wloss>\d+)$")
# train_eng.py:80,82 -> '<epoch>-<val_acc>-<test_acc>-<test_mse>.pth'
FILE_RE = re.compile(r"^(?P<epoch>\d+)-(?P<val>[0-9.]+)-(?P<test>[0-9.]+)-(?P<mse>[0-9.]+)\.pth$")
VALID_DEPTHS = {"resnet": {"18", "34", "50", "101", "152"}, "vgg": {"16", "19", "16bn", "19bn"},
                "densenet": {"121", "169", "201"}, "inception": {"v3"}}
FIELDS = ["architecture", "depth", "model", "optimiser", "wloss", "loss_decoded", "epoch",
          "val_accuracy", "test_accuracy", "test_mse", "naming_scheme", "deviations_from_code",
          "path", "bytes"]


def decode(path, size):
    p = PurePosixPath(path)
    base = dict.fromkeys(FIELDS, "")
    base.update(path=path, bytes=size)
    name, fname = p.parent.name, p.name
    m, f = NAME_RE.match(name), FILE_RE.match(fname)
    if not (m and f):
        base["naming_scheme"] = "not ClsKL train_kl.py/train_eng.py scheme; not decoded"
        return base
    dev = []
    if f["epoch"] != f["epoch"].zfill(2):
        dev.append(f"epoch '{f['epoch']}' not zero-padded (train_eng.py:80 zfill(2) gives '{f['epoch'].zfill(2)}')")
    # train_eng.py:17 writes <model_dir>/<best_model_name>/<session>/<file>;
    # the archive has <model_dir>/<grouping dir>/<best_model_name>/<file>
    dev.append("no <session> directory between <best_model_name> and file (train_eng.py:17)")
    dev.append(f"extra grouping directory '{p.parent.parent.name}' above <best_model_name>")
    if p.parent.parent.parent.name != "cmpLoss":
        dev.append(f"model_dir '{p.parent.parent.parent.name}' != default 'cmpLoss' (train_kl.py:29)")
    if m["depth"] not in VALID_DEPTHS[m["net_type"]]:
        dev.append(f"depth '{m['depth']}' not accepted by model.py for {m['net_type']}")
    base.update(
        architecture=m["net_type"], depth=m["depth"], model=f"{m['net_type']}-{m['depth']}",
        optimiser=m["optim"], wloss=int(m["wloss"]),
        loss_decoded="CrossEntropyLoss" if int(m["wloss"]) == 0 else "weighted_loss (matrix not recorded in name)",
        epoch=int(f["epoch"]), val_accuracy=float(f["val"]), test_accuracy=float(f["test"]),
        test_mse=float(f["mse"]), naming_scheme="ClsKL train_kl.py:47 + train_eng.py:80-83",
        deviations_from_code="; ".join(dev))
    return base


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", default="data/raw/KneeXrayData.zip")
    ap.add_argument("--out", default="outputs/tables/T0_shipped_checkpoints.csv")
    args = ap.parse_args()

    with zipfile.ZipFile(args.zip, "r") as z:  # central directory only; members never opened
        entries = [(i.filename, i.file_size) for i in z.infolist()
                   if not i.is_dir() and i.filename.lower().endswith(".pth")]
    rows = [decode(p, s) for p, s in entries]
    decoded = [r for r in rows if r["model"]]
    other = [r for r in rows if not r["model"]]
    decoded.sort(key=lambda r: (r["architecture"], r["depth"], r["wloss"]))
    other.sort(key=lambda r: r["path"])
    rows = decoded + other

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} .pth entries: {len(decoded)} decoded with the ClsKL scheme, {len(other)} not")
    for r in other:
        print(f"  not decoded: {r['path']}")
    print(f"\n{'model':<14}{'wloss':>6}{'epoch':>7}{'val_acc':>9}{'test_acc':>10}{'test_mse':>10}")
    for r in decoded:
        print(f"{r['model']:<14}{r['wloss']:>6}{r['epoch']:>7}{r['val_accuracy']:>9.3f}"
              f"{r['test_accuracy']:>10.3f}{r['test_mse']:>10.3f}")

    by_model = defaultdict(dict)
    for r in decoded:
        by_model[r["model"]].setdefault(r["wloss"], []).append(r)

    print("\n1. Both wloss=0 and wloss=1 present per architecture (net_type-depth)?")
    for model in sorted(by_model):
        have = sorted(by_model[model])
        dup = any(len(v) > 1 for v in by_model[model].values())
        print(f"   {model:<14} wloss present {have}  {'YES' if have == [0, 1] else 'NO'}"
              f"{'  (duplicate wloss value)' if dup else ''}")

    print("\n2. Highest test_accuracy:")
    best = max(r["test_accuracy"] for r in decoded)
    for r in decoded:
        if r["test_accuracy"] == best:
            print(f"   {r['model']} wloss={r['wloss']}: test_acc {best:.3f} (val {r['val_accuracy']:.3f}, "
                  f"test_mse {r['test_mse']:.3f}, epoch {r['epoch']})")

    print("\n3. test_accuracy(wloss=1) - test_accuracy(wloss=0), per architecture")
    print("   (filename values are rounded to 3 dp, so each difference carries +/-0.001 rounding error)")
    for model in sorted(by_model):
        d = by_model[model]
        if 0 in d and 1 in d and len(d[0]) == len(d[1]) == 1:
            diff = d[1][0]["test_accuracy"] - d[0][0]["test_accuracy"]
            print(f"   {model:<14} {d[1][0]['test_accuracy']:.3f} - {d[0][0]['test_accuracy']:.3f} = {diff:+.3f}")
        else:
            print(f"   {model:<14} n/a")

    counts = defaultdict(int)
    for r in decoded:
        for x in r["deviations_from_code"].split("; "):
            key = ("single-digit epoch not zero-padded (train_eng.py:80 zfill(2))" if x.startswith("epoch")
                   else "extra per-architecture grouping directory above <best_model_name>"
                   if x.startswith("extra grouping") else x)
            counts[key] += 1
    print("\nPath deviations from the code's naming scheme:")
    for x, n in sorted(counts.items()):
        print(f"   - {x}: {n}/{len(decoded)} files")
    print(f"\nWrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
