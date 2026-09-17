"""Read-only inventory of the raw Mendeley release (DOI 10.17632/56rmx5bjcr.1).

Works on the downloaded archive directly (zip members are read, never extracted)
or on an extracted directory. Nothing under the input is written, moved or deleted,
and .pth checkpoints are listed but never opened.

Output: outputs/tables/T0_inventory.csv, long format with columns
    section, source, path, category, count, bytes, detail
Sections:
    archive          one row per input: size on disk, sha256
    tree             directories to depth 4: recursive file count and bytes
    dir_files        every directory: direct file count and bytes per extension
    kl_counts        kneeKL224 image count per {train,val,test,auto_test} x {0..4}
    image_sample     200 kneeKL224 images (fixed seed): mode, WxH
    total_size       on-disk and uncompressed totals
    special          checkpoints, auto_test, kneeKL299, DetKnee, baselineKLG.json

Usage: python -m src.data.inventory [--raw data/raw] [--out outputs/tables/T0_inventory.csv]
"""

import argparse
import csv
import hashlib
import io
import os
import random
import re
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import PurePosixPath

from PIL import Image

TREE_DEPTH = 4
SAMPLE_N = 200
SAMPLE_SEED = 1234
SPLITS = ["train", "val", "test", "auto_test"]
GRADES = ["0", "1", "2", "3", "4"]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
EXPECTED = {"test": 1656, "train+val+test": 8260}  # REPLICATION_PLAN.md section 1.2 [3P]
IGNORED = re.compile(r"(^|/)(__MACOSX|\.DS_Store$)")
CSV_FIELDS = ["section", "source", "path", "category", "count", "bytes", "detail"]


class Source:
    """A read-only view of one input: a zip archive or a directory tree."""

    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path.rstrip("/"))
        self.is_zip = zipfile.is_zipfile(path) if os.path.isfile(path) else False
        self.files = {}  # relpath -> uncompressed size
        self.ignored = 0
        if self.is_zip:
            self._zip = zipfile.ZipFile(path, "r")
            for info in self._zip.infolist():
                if info.is_dir():
                    continue
                if IGNORED.search(info.filename):
                    self.ignored += 1
                    continue
                self.files[info.filename] = info.file_size
        else:
            for root, dirs, names in os.walk(path, followlinks=False):
                dirs.sort()
                for n in names:
                    full = os.path.join(root, n)
                    rel = os.path.relpath(full, path).replace(os.sep, "/")
                    if IGNORED.search(rel):
                        self.ignored += 1
                        continue
                    self.files[rel] = os.lstat(full).st_size

    def dirs(self):
        """All directories implied by file paths (zips may omit directory entries)."""
        out = set()
        for rel in self.files:
            parts = rel.split("/")[:-1]
            for k in range(1, len(parts) + 1):
                out.add("/".join(parts[:k]))
        return out

    def read_bytes(self, rel):
        if self.is_zip:
            return self._zip.read(rel)
        with open(os.path.join(self.path, rel), "rb") as f:
            return f.read()

    def open_image(self, rel):
        if self.is_zip:
            return Image.open(io.BytesIO(self._zip.read(rel)))
        return Image.open(os.path.join(self.path, rel))

    def on_disk_bytes(self):
        if self.is_zip:
            return os.stat(self.path).st_size
        total = 0
        for rel in self.files:
            st = os.lstat(os.path.join(self.path, rel))
            total += st.st_blocks * 512
        return total


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def ext_of(rel):
    return PurePosixPath(rel).suffix.lower() or "(none)"


def row(section, src, path="", category="", count="", nbytes="", detail=""):
    return dict(section=section, source=src.name, path=path, category=category,
                count=count, bytes=nbytes, detail=detail)


def inventory(src, with_sha):
    rows = []
    dirs = src.dirs()

    # archive
    if src.is_zip:
        rows.append(row("archive", src, src.name, "zip_size", nbytes=os.stat(src.path).st_size))
        if with_sha:
            rows.append(row("archive", src, src.name, "sha256", detail=sha256(src.path)))
    rows.append(row("archive", src, src.name, "ignored_entries", count=src.ignored,
                    detail="__MACOSX / .DS_Store"))

    # recursive and direct aggregates per directory
    rec_count, rec_bytes = Counter(), Counter()
    direct = defaultdict(Counter)
    direct_bytes = defaultdict(Counter)
    for rel, size in src.files.items():
        parts = rel.split("/")
        parent = "/".join(parts[:-1]) or "."
        direct[parent][ext_of(rel)] += 1
        direct_bytes[parent][ext_of(rel)] += size
        for k in range(1, len(parts)):
            d = "/".join(parts[:k])
            rec_count[d] += 1
            rec_bytes[d] += size

    # tree to depth 4
    for d in sorted(dirs):
        depth = d.count("/") + 1
        if depth <= TREE_DEPTH:
            rows.append(row("tree", src, d, f"depth={depth}", rec_count[d], rec_bytes[d]))

    # per-directory file counts and extensions
    for d in sorted(direct):
        for ext in sorted(direct[d]):
            rows.append(row("dir_files", src, d, ext, direct[d][ext], direct_bytes[d][ext]))

    # kneeKL224 split x grade
    kl_roots = sorted(d for d in dirs if PurePosixPath(d).name == "kneeKL224")
    kl_images = []
    for root in kl_roots:
        prefix = root + "/"
        cells = Counter()
        unexpected = Counter()
        for rel in src.files:
            if not rel.startswith(prefix) or ext_of(rel) not in IMAGE_EXTS:
                continue
            kl_images.append(rel)
            parts = rel[len(prefix):].split("/")
            if len(parts) == 3 and parts[0] in SPLITS and parts[1] in GRADES:
                cells[(parts[0], parts[1])] += 1
            else:
                unexpected["/".join(parts[:-1]) or "."] += 1
        for split in SPLITS:
            for grade in GRADES:
                rows.append(row("kl_counts", src, f"{root}/{split}/{grade}",
                                f"{split}/{grade}", cells[(split, grade)], detail=root))
            rows.append(row("kl_counts", src, f"{root}/{split}", f"{split}/total",
                            sum(cells[(split, g)] for g in GRADES), detail=root))
        for where, n in sorted(unexpected.items()):
            rows.append(row("kl_counts", src, f"{root}/{where}", "UNEXPECTED_LOCATION", n, detail=root))

    # image sample
    sample = sorted(kl_images)
    rng = random.Random(SAMPLE_SEED)
    sample = sorted(rng.sample(sample, min(SAMPLE_N, len(sample))))
    for rel in sample:
        try:
            with src.open_image(rel) as im:  # header only; pixels are not decoded
                rows.append(row("image_sample", src, rel, im.mode, 1, src.files[rel],
                                f"{im.size[0]}x{im.size[1]}"))
        except Exception as e:  # report, do not hide, unreadable images
            rows.append(row("image_sample", src, rel, "UNREADABLE", 0, src.files[rel], repr(e)))

    # total size
    rows.append(row("total_size", src, src.name, "on_disk_bytes", len(src.files), src.on_disk_bytes()))
    rows.append(row("total_size", src, src.name, "uncompressed_bytes", len(src.files),
                    sum(src.files.values())))

    # special items (checkpoints are listed only, never opened)
    found = Counter()
    for rel, size in sorted(src.files.items()):
        if ext_of(rel) == ".pth":
            wm = re.search(r"(^|/)(model_matrix|wm0[1-4])(/|$)", rel)
            cat = "checkpoint_weight_matrix" if wm else "checkpoint"
            rows.append(row("special", src, rel, cat, 1, size))
            found[cat] += 1
        if PurePosixPath(rel).name == "baselineKLG.json":
            rows.append(row("special", src, rel, "baselineKLG.json", 1, size))
            found["baselineKLG.json"] += 1
    for d in sorted(dirs):
        name = PurePosixPath(d).name
        for cat, hit in [("auto_test", name == "auto_test"),
                         ("kneeKL299", "kneekl299" in name.lower()),
                         ("DetKnee", "detknee" in name.lower())]:
            if hit:
                rows.append(row("special", src, d, cat, rec_count[d], rec_bytes[d], "directory"))
                found[cat] += 1
    for rel, size in sorted(src.files.items()):  # non-directory name matches
        name = PurePosixPath(rel).name.lower()
        for cat, key in [("kneeKL299", "kneekl299"), ("DetKnee", "detknee")]:
            if key in name:
                rows.append(row("special", src, rel, cat, 1, size, "file"))
                found[cat] += 1
    for cat in ["checkpoint_weight_matrix", "checkpoint", "auto_test", "kneeKL299",
                "DetKnee", "baselineKLG.json"]:
        if not found[cat]:
            rows.append(row("special", src, "", cat, 0, detail="NOT_FOUND"))
    return rows


def fmt_bytes(n):
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024


def summarise(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["section"]].append(r)
    print("=" * 72)
    for r in by["archive"]:
        val = r["detail"] if r["category"] == "sha256" else (r["bytes"] or r["count"])
        print(f"[archive] {r['source']}: {r['category']} = {val}")
    for r in by["total_size"]:
        print(f"[size] {r['source']}: {r['category']} = {fmt_bytes(r['bytes'])} ({r['bytes']} bytes, {r['count']} files)")

    print("\n[tree] directories to depth 4 (recursive files, bytes)")
    for r in by["tree"]:
        depth = int(r["category"].split("=")[1])
        print(f"  {'  ' * (depth - 1)}{PurePosixPath(r['path']).name}/  {r['count']} files, {fmt_bytes(r['bytes'])}")

    print("\n[extensions] totals across all directories")
    ext_tot = Counter()
    for r in by["dir_files"]:
        ext_tot[r["category"]] += r["count"]
    for ext, n in ext_tot.most_common():
        print(f"  {ext}: {n}")

    print("\n[kneeKL224] images per split x KL grade")
    roots = sorted({(r["source"], r["detail"]) for r in by["kl_counts"]})
    for source, root in roots:
        print(f"  {source}: {root}")
        print(f"    {'split':<10}" + "".join(f"{g:>7}" for g in GRADES) + f"{'total':>8}")
        split_tot = {}
        for split in SPLITS:
            counts = [next((r["count"] for r in by["kl_counts"] if r["source"] == source
                            and r["path"] == f"{root}/{split}/{g}"), 0) for g in GRADES]
            split_tot[split] = sum(counts)
            print(f"    {split:<10}" + "".join(f"{c:>7}" for c in counts) + f"{sum(counts):>8}")
        tvt = split_tot["train"] + split_tot["val"] + split_tot["test"]
        for label, got in [("test", split_tot["test"]), ("train+val+test", tvt)]:
            ok = "OK" if got == EXPECTED[label] else "MISMATCH"
            print(f"    check {label}: {got} (expected {EXPECTED[label]}) {ok}")
    for r in by["kl_counts"]:
        if r["category"] == "UNEXPECTED_LOCATION":
            print(f"  UNEXPECTED: {r['count']} images in {r['path']}")

    print(f"\n[image_sample] {len(by['image_sample'])} kneeKL224 images, seed {SAMPLE_SEED}")
    combos = Counter((r["category"], r["detail"]) for r in by["image_sample"])
    for (mode, dims), n in combos.most_common():
        print(f"  mode={mode} size={dims}: {n}")

    print("\n[special]")
    for r in by["special"]:
        if r["detail"] == "NOT_FOUND":
            print(f"  {r['category']}: NOT FOUND")
        else:
            extra = f", {r['count']} files" if r["detail"] == "directory" else ""
            print(f"  {r['category']}: {r['path']} ({fmt_bytes(r['bytes'])}{extra})")
    print("=" * 72)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--raw", default="data/raw", help="zip file, directory, or folder of them")
    ap.add_argument("--out", default="outputs/tables/T0_inventory.csv")
    ap.add_argument("--no-sha", action="store_true", help="skip SHA-256 of archives")
    args = ap.parse_args()

    if os.path.isdir(args.raw):
        entries = sorted(e for e in os.listdir(args.raw) if not e.startswith("."))
        inputs = [os.path.join(args.raw, e) for e in entries]
    else:
        inputs = [args.raw]
    if not inputs:
        sys.exit(f"No inputs found under {args.raw}")

    rows = []
    for path in inputs:
        print(f"Inventorying {path} ...", file=sys.stderr)
        rows.extend(inventory(Source(path), with_sha=not args.no_sha))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)
    summarise(rows)
    print(f"Wrote {len(rows)} rows to {args.out}")


if __name__ == "__main__":
    main()
