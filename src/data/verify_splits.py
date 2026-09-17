"""Verify split integrity of the kneeKL224 manifests. Every failed check raises AssertionError.

Inputs:  data/processed/manifests/{train,val,test,auto_test}.csv (src/data/build_manifests.py),
         data/raw/KneeXrayData.zip (read-only; image bytes are hashed for check 2b)
Outputs: outputs/tables/T0_split_audit.csv   realised KL distribution, fold x grade
         outputs/tables/T0_split_checks.csv  one row per check and its result

Folds for the leakage checks are train, val and test. auto_test is not an independent fold:
it holds detector-cropped images of the test patients, so it is checked as a subset of test.

Checks (raise on failure):
  1   no patient_id appears in more than one of train/val/test
  2a  no filepath appears in more than one fold
  2b  no image (patient_id + laterality) and no byte-identical image content appears in more than one
      of train/val/test, and no auto_test image is byte-identical to a train or val image
  3   both knees of every patient are in the same fold; auto_test patients are all test patients
  4   realised KL distribution per fold is written (reported, not asserted). Also reported, not
      asserted: whether per-grade patient counts match the authors' 70/10/20 int() slicing on the
      right-knee grade (DetJoint/preprocess/split_train_val_test.py:26-29, 48-57). A mismatch would
      not by itself show leakage, since the grading labels need not equal baselineKLG.json.

Usage: python -m src.data.verify_splits
"""

import argparse
import csv
import hashlib
import os
from collections import Counter, defaultdict

from src.data.inventory import Source

FOLDS = ["train", "val", "test"]
ALL = FOLDS + ["auto_test"]
GRADES = [0, 1, 2, 3, 4]


def fail(msg):
    raise AssertionError(msg)


def load(manifest_dir):
    rows = {}
    for split in ALL:
        with open(os.path.join(manifest_dir, f"{split}.csv"), newline="") as fh:
            rows[split] = [dict(r, kl_grade=int(r["kl_grade"])) for r in csv.DictReader(fh)]
    return rows


def check(results, name, ok, detail):
    results.append(dict(check=name, passed=ok, detail=detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        fail(f"{name}: {detail}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--manifests", default="data/processed/manifests")
    ap.add_argument("--raw", default="data/raw/KneeXrayData.zip")
    ap.add_argument("--audit_out", default="outputs/tables/T0_split_audit.csv")
    ap.add_argument("--checks_out", default="outputs/tables/T0_split_checks.csv")
    args = ap.parse_args()

    rows = load(args.manifests)
    results = []
    print("Split integrity checks")

    # 1. patient_id in at most one of train/val/test
    folds_of = defaultdict(set)
    for split in FOLDS:
        for r in rows[split]:
            folds_of[r["patient_id"]].add(split)
    multi = {p: sorted(s) for p, s in folds_of.items() if len(s) > 1}
    check(results, "1 patient_id in one fold only", not multi,
          f"{len(folds_of)} patients across train/val/test; {len(multi)} in >1 fold"
          + (f", e.g. {list(multi.items())[:5]}" if multi else ""))

    # 2a. filepath in at most one fold
    fp = Counter(r["filepath"] for split in ALL for r in rows[split])
    dup_fp = [k for k, c in fp.items() if c > 1]
    check(results, "2a filepath in one fold only", not dup_fp,
          f"{len(fp)} filepaths; {len(dup_fp)} repeated" + (f", e.g. {dup_fp[:5]}" if dup_fp else ""))

    # 2b. image identity (patient_id + laterality) and byte content across folds
    key_folds = defaultdict(set)
    for split in FOLDS:
        for r in rows[split]:
            key_folds[(r["patient_id"], r["laterality"])].add(split)
    dup_key = {k: sorted(s) for k, s in key_folds.items() if len(s) > 1}
    check(results, "2b knee (patient_id+laterality) in one fold only", not dup_key,
          f"{len(key_folds)} knees; {len(dup_key)} in >1 fold")

    src = Source(args.raw)
    hash_folds = defaultdict(set)
    within = Counter()
    for split in ALL:
        seen = Counter()
        for r in rows[split]:
            h = hashlib.sha256(src.read_bytes(r["filepath"])).hexdigest()
            hash_folds[h].add(split)
            seen[h] += 1
        within[split] = sum(c - 1 for c in seen.values() if c > 1)
    cross = {h: sorted(s) for h, s in hash_folds.items() if len(set(s) & set(FOLDS)) > 1}
    auto_leak = {h: sorted(s) for h, s in hash_folds.items() if "auto_test" in s and s & {"train", "val"}}
    test_auto_same = sum(1 for s in hash_folds.values() if {"test", "auto_test"} <= s)
    check(results, "2b byte-identical image in >1 of train/val/test", not cross,
          f"{len(hash_folds)} distinct image hashes; {len(cross)} shared across train/val/test")
    check(results, "2b auto_test image byte-identical to a train/val image", not auto_leak,
          f"{len(auto_leak)} shared")
    results.append(dict(check="info: byte-identical duplicates within a fold", passed="",
                        detail="; ".join(f"{s}={within[s]}" for s in ALL)))
    results.append(dict(check="info: byte-identical test/auto_test pairs", passed="",
                        detail=str(test_auto_same)))
    print(f"  [info] duplicates within a fold: {dict(within)}; byte-identical test/auto_test pairs: {test_auto_same}")

    # 3. both knees in the same fold; auto_test is a subset of test
    sides = defaultdict(lambda: defaultdict(set))
    for split in FOLDS:
        for r in rows[split]:
            sides[r["patient_id"]][r["laterality"]].add(split)
    split_knees = [p for p, d in sides.items() if len(set().union(*d.values())) > 1]
    check(results, "3 both knees of a patient in the same fold", not split_knees,
          f"{len(split_knees)} patients with knees in different folds")
    one_knee = {s: sum(1 for p in {r['patient_id'] for r in rows[s]}
                       if len({r['laterality'] for r in rows[s] if r['patient_id'] == p}) == 1)
                for s in ALL}
    results.append(dict(check="info: patients with only one knee image", passed="",
                        detail="; ".join(f"{s}={one_knee[s]}" for s in ALL)))
    print(f"  [info] patients with only one knee image: {one_knee}")
    test_pat = {r["patient_id"] for r in rows["test"]}
    auto_pat = {r["patient_id"] for r in rows["auto_test"]}
    test_knees = {(r["patient_id"], r["laterality"]) for r in rows["test"]}
    check(results, "3 auto_test patients are all test patients", auto_pat <= test_pat,
          f"{len(auto_pat)} auto_test patients; {len(auto_pat - test_pat)} not in test")
    known = [r for r in rows["auto_test"] if r["laterality"] != "unknown"]
    unknown = [r for r in rows["auto_test"] if r["laterality"] == "unknown"]
    auto_knees = {(r["patient_id"], r["laterality"]) for r in known}
    check(results, "3 auto_test knees (known side) are all test knees", auto_knees <= test_knees,
          f"{len(auto_knees)} auto_test knees with known side; {len(auto_knees - test_knees)} not in test")
    test_grades = defaultdict(set)
    for r in rows["test"]:
        test_grades[r["patient_id"]].add(r["kl_grade"])
    bad = [r["filepath"] for r in unknown if r["kl_grade"] not in test_grades[r["patient_id"]]]
    check(results, "3 auto_test crops of unknown side carry the grade of one of that patient's test knees", not bad,
          f"{len(unknown)} crops of unknown side; {len(bad)} with a grade matching neither test knee")
    results.append(dict(check="info: test knees absent from auto_test", passed="",
                        detail=str(len(rows["test"]) - len(rows["auto_test"]))))

    # 4. realised KL distribution per fold
    audit = []
    for split in ALL:
        n = len(rows[split])
        c = Counter(r["kl_grade"] for r in rows[split])
        cR = Counter(r["kl_grade"] for r in rows[split] if r["laterality"] == "R")
        cL = Counter(r["kl_grade"] for r in rows[split] if r["laterality"] == "L")
        cU = Counter(r["kl_grade"] for r in rows[split] if r["laterality"] not in ("L", "R"))
        for g in GRADES:
            audit.append(dict(fold=split, kl_grade=g, n_images=c[g], prop_images=f"{c[g] / n:.4f}",
                              n_right_knee=cR[g], n_left_knee=cL[g], n_unknown_side=cU[g]))
        audit.append(dict(fold=split, kl_grade="all", n_images=n, prop_images="1.0000",
                          n_right_knee=sum(cR.values()), n_left_knee=sum(cL.values()),
                          n_unknown_side=sum(cU.values())))
    os.makedirs(os.path.dirname(args.audit_out), exist_ok=True)
    with open(args.audit_out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(audit[0]))
        w.writeheader()
        w.writerows(audit)

    print("\n4. Realised KL distribution, images (proportion)")
    print(f"  {'fold':<10}" + "".join(f"{'KL' + str(g):>15}" for g in GRADES) + f"{'total':>8}")
    for split in ALL:
        cells = [a for a in audit if a["fold"] == split and a["kl_grade"] != "all"]
        print(f"  {split:<10}" + "".join(f"{a['n_images']:>7} ({float(a['prop_images']):.3f})" for a in cells)
              + f"{len(rows[split]):>8}")

    print("\n4. Right-knee stratification vs the authors' int() slicing (reported, not asserted)")
    r_grade = {}
    for split in FOLDS:
        for r in rows[split]:
            if r["laterality"] == "R":
                r_grade[r["patient_id"]] = (r["kl_grade"], split)
    all_match = True
    for g in GRADES:
        n = sum(1 for kg, _ in r_grade.values() if kg == g)
        exp = {"train": int(n * 0.7), "val": int(n * 0.8) - int(n * 0.7), "test": n - int(n * 0.8)}
        got = {s: sum(1 for kg, sp in r_grade.values() if kg == g and sp == s) for s in FOLDS}
        match = exp == got
        all_match &= match
        results.append(dict(check=f"info: R-knee KL{g} patients match 70/10/20 int() slicing", passed=match,
                            detail=f"n={n} expected {exp} realised {got}"))
        print(f"  KL{g}: n={n:>4} expected {exp} realised {got} {'match' if match else 'DIFFERS'}")

    with open(args.checks_out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["check", "passed", "detail"])
        w.writeheader()
        w.writerows(results)
    print(f"\nAll assertions passed. Wrote {args.audit_out} and {args.checks_out}")


if __name__ == "__main__":
    main()
