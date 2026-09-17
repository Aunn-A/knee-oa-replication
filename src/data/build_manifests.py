"""Build per-fold image manifests for kneeKL224 from the raw Mendeley release (read-only).

Output: data/processed/manifests/{train,val,test,auto_test}.csv
Columns: filepath, kl_grade, patient_id, laterality, split

filepath is relative to the archive root (e.g. KneeXrayData/ClsKLData/kneeKL224/train/0/9676041L.png),
so it resolves inside KneeXrayData.zip or under any directory the archive is extracted into.

Parsing rules (established from the full file list, not a sample):
- kl_grade   = parent folder name, one of 0-4.
- train/val/test filenames are <patient_id><L|R>.png. patient_id is the 7-digit OAI ID; laterality
  is the letter. All 8,260 names match, and every patient has exactly one L and one R per fold.
- auto_test filenames are <patient_id>_<1|2>.png (crops from the automatic joint detector). The digit is
  the detection order, not the side. When a patient has BOTH crops, 1 -> R and 2 -> L. [INF] Not stated
  by the authors. Evidence: in all 330 test patients whose L and R grades differ and who have both crops,
  _1 carries the R grade and _2 the L grade (330/330; reverse 0/330). This fits the radiographic convention
  (the patient's right knee is on the image's left, so the first knee detected left to right is the right).
  When a patient has ONLY _1, the side is not recoverable from the name: among those 96 patients, _1
  matches the R grade in 26, the L grade in 21, and 49 have equal L/R grades. Their laterality is written
  as "unknown" and is NOT inferred from grades (that would make grade-by-side analyses circular).
  See DISCREPANCY_LOG D12.
Any filename that does not match its fold's pattern raises; nothing is guessed.

Usage: python -m src.data.build_manifests [--raw data/raw/KneeXrayData.zip]
"""

import argparse
import csv
import os
import re
from collections import defaultdict

from src.data.inventory import Source

KL_ROOT = "KneeXrayData/ClsKLData/kneeKL224/"
SPLITS = ["train", "val", "test", "auto_test"]
GRADES = {"0", "1", "2", "3", "4"}
LR_NAME = re.compile(r"^(?P<pid>\d{7})(?P<side>[LR])\.png$")
AUTO_NAME = re.compile(r"^(?P<pid>\d{7})_(?P<side>[12])\.png$")
AUTO_SIDE_IF_BOTH = {"1": "R", "2": "L"}  # [INF], only when both crops exist; see docstring and D12
UNKNOWN = "unknown"
FIELDS = ["filepath", "kl_grade", "patient_id", "laterality", "split"]


def parse(rel):
    parts = rel[len(KL_ROOT):].split("/")
    if len(parts) != 3:
        raise ValueError(f"unexpected depth under kneeKL224: {rel}")
    split, grade, fname = parts
    if split not in SPLITS:
        raise ValueError(f"unknown split folder '{split}': {rel}")
    if grade not in GRADES:
        raise ValueError(f"unknown KL grade folder '{grade}': {rel}")
    if split == "auto_test":
        m = AUTO_NAME.match(fname)
        side = m["side"] if m else None  # detection-order digit; resolved to R/L/unknown in build()
    else:
        m = LR_NAME.match(fname)
        side = m["side"] if m else None
    if not m:
        raise ValueError(f"filename does not match the {split} pattern: {rel}")
    return dict(filepath=rel, kl_grade=int(grade), patient_id=m["pid"], laterality=side, split=split)


def build(src):
    rows = defaultdict(list)
    for rel in src.files:
        if rel.startswith(KL_ROOT):
            r = parse(rel)
            rows[r["split"]].append(r)
    digits = defaultdict(set)
    for r in rows["auto_test"]:
        digits[r["patient_id"]].add(r["laterality"])
    for r in rows["auto_test"]:
        have = digits[r["patient_id"]]
        if have == {"1", "2"}:
            r["laterality"] = AUTO_SIDE_IF_BOTH[r["laterality"]]
        elif have == {"1"}:
            r["laterality"] = UNKNOWN
        else:
            raise ValueError(f"auto_test patient {r['patient_id']} has crops {sorted(have)}; expected _1 or _1+_2")
    for split in SPLITS:
        rows[split].sort(key=lambda r: (r["patient_id"], r["laterality"], r["kl_grade"]))
        keys = [(r["patient_id"], r["laterality"]) for r in rows[split]]
        if len(keys) != len(set(keys)):
            raise ValueError(f"{split}: a (patient_id, laterality) appears more than once")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", default="data/raw/KneeXrayData.zip")
    ap.add_argument("--out_dir", default="data/processed/manifests")
    args = ap.parse_args()

    rows = build(Source(args.raw))
    os.makedirs(args.out_dir, exist_ok=True)
    for split in SPLITS:
        path = os.path.join(args.out_dir, f"{split}.csv")
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows[split])
        n_pat = len({r["patient_id"] for r in rows[split]})
        print(f"{split:<10} {len(rows[split]):>5} images  {n_pat:>4} patients  -> {path}")


if __name__ == "__main__":
    main()
