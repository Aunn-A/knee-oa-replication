"""Extract kneeKL224 from the raw archive into data/interim/ for the ported folder-based loader.

data/raw is only read. Zip members are CRC-checked on read by zipfile. The extracted tree is then checked
against the manifests: every manifest filepath exists with the archive's byte size, and nothing extra is present.

Output: data/interim/kneeKL224/{train,val,test,auto_test}/{0..4}/*.png
Usage:  python -m src.data.extract_kneekl224
"""

import argparse
import csv
import os
import zipfile

PREFIX = "KneeXrayData/ClsKLData/"
ROOT = PREFIX + "kneeKL224/"
SPLITS = ["train", "val", "test", "auto_test"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--zip", default="data/raw/KneeXrayData.zip")
    ap.add_argument("--out", default="data/interim")
    ap.add_argument("--manifests", default="data/processed/manifests")
    args = ap.parse_args()

    expected = {}
    for split in SPLITS:
        with open(os.path.join(args.manifests, f"{split}.csv"), newline="") as fh:
            for r in csv.DictReader(fh):
                expected[r["filepath"]] = None

    n = 0
    with zipfile.ZipFile(args.zip) as z:
        for info in z.infolist():
            if info.is_dir() or not info.filename.startswith(ROOT):
                continue
            dest = os.path.join(args.out, info.filename[len(PREFIX):])
            os.makedirs(os.path.dirname(dest), exist_ok=True)
            data = z.read(info)  # raises BadZipFile on CRC mismatch
            with open(dest, "wb") as fh:
                fh.write(data)
            if info.filename not in expected:
                raise AssertionError(f"archive file not in manifests: {info.filename}")
            expected[info.filename] = info.file_size
            n += 1

    missing = [k for k, v in expected.items() if v is None]
    if missing:
        raise AssertionError(f"{len(missing)} manifest files not in archive, e.g. {missing[:3]}")
    on_disk = []
    for root, _, files in os.walk(os.path.join(args.out, "kneeKL224")):
        on_disk += [os.path.join(root, f) for f in files]
    if len(on_disk) != len(expected):
        raise AssertionError(f"extracted tree has {len(on_disk)} files, manifests list {len(expected)}")
    for k, size in expected.items():
        p = os.path.join(args.out, k[len(PREFIX):])
        if os.path.getsize(p) != size:
            raise AssertionError(f"size mismatch: {p}")
    print(f"extracted {n} files to {args.out}/kneeKL224; all {len(expected)} manifest files present with archive sizes")


if __name__ == "__main__":
    main()
