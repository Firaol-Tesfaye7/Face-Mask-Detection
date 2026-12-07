"""Verify the raw dataset and build leak-free train / validation / test splits.

Steps
 1. Scan dataset/raw/<class>/ and decode EVERY file (content-based, not extension-based).
 2. Report corrupted / unreadable files (excluded).
 3. Exact duplicates (SHA-256): keep one copy; files that appear in BOTH classes are
    label-conflicts and are excluded entirely.
 4. Near-duplicates (64-bit difference hash, Hamming distance <= --near-threshold) are
    clustered into groups. Whole groups go to ONE split, so near-identical images can
    never sit in train and test at the same time (data-leakage guard).
 5. Copy images to dataset/processed/{train,validation,test}/<class>/ (originals untouched).
 6. Write split_manifest.csv, dataset_report.json and a sample grid figure.

Usage:  python training/prepare_dataset.py [--seed 42] [--val 0.15] [--test 0.15]
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLASS_NAMES, PROCESSED_DIR, RAW_DIR, RESULTS_DIR, ROOT, SPLITS, read_image_file  # noqa: E402,I001
from common import InvalidImageError  # noqa: E402

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def dhash(bgr: np.ndarray) -> int:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
    bits = (small[:, 1:] > small[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def find_groups(hashes: np.ndarray, threshold: int) -> np.ndarray:
    """Union-find over pairs with Hamming distance <= threshold. Returns group id per item."""
    n = len(hashes)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    pairs = 0
    for start in range(0, n, 256):
        block = hashes[start:start + 256]
        xor = block[:, None] ^ hashes[None, :]
        dist = _POPCOUNT[xor.view(np.uint8).reshape(*xor.shape, 8)].sum(axis=2)
        rows, cols = np.nonzero(dist <= threshold)
        for r, c in zip(rows, cols):
            i, j = start + int(r), int(c)
            if i < j:
                pairs += 1
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    return np.array([find(i) for i in range(n)]), pairs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--near-threshold", type=int, default=2, help="max dHash Hamming distance for near-duplicates")
    args = ap.parse_args()

    # ---- 1/2. scan + decode ---------------------------------------------------
    records, corrupted = [], []
    raw_counts = {}
    for cname in CLASS_NAMES:
        files = sorted(p for p in (RAW_DIR / cname).iterdir() if p.is_file())
        raw_counts[cname] = len(files)
        for p in files:
            try:
                data = p.read_bytes()
                img = read_image_file(p)
            except (InvalidImageError, OSError) as exc:
                corrupted.append({"class": cname, "file": p.name, "reason": str(exc)})
                continue
            h, w = img.shape[:2]
            records.append({
                "class": cname, "filename": p.name, "ext": p.suffix.lower(),
                "sha256": hashlib.sha256(data).hexdigest(), "dhash": dhash(img),
                "width": w, "height": h, "bytes": len(data),
            })
    print(f"Raw files: {raw_counts}  | decodable: {len(records)}  | corrupted: {len(corrupted)}")

    # ---- 3. exact duplicates --------------------------------------------------
    by_sha = collections.defaultdict(list)
    for r in records:
        by_sha[r["sha256"]].append(r)
    conflict_hashes = {s for s, rs in by_sha.items() if len({r["class"] for r in rs}) > 1}
    kept, exact_dups_removed, conflicts_removed = [], [], []
    for s, rs in by_sha.items():
        if s in conflict_hashes:
            conflicts_removed.extend(rs)
            continue
        kept.append(rs[0])
        exact_dups_removed.extend(rs[1:])
    kept.sort(key=lambda r: (r["class"], r["filename"]))
    print(f"Exact duplicates removed: {len(exact_dups_removed)} | cross-class conflicts removed: {len(conflicts_removed)}")

    # ---- 4. near-duplicate groups --------------------------------------------
    hashes = np.array([r["dhash"] for r in kept], dtype=np.uint64)
    group_ids, near_pairs = find_groups(hashes, args.near_threshold)
    for r, g in zip(kept, group_ids):
        r["group"] = int(g)
    groups = collections.defaultdict(list)
    for r in kept:
        groups[r["group"]].append(r)
    multi = [g for g in groups.values() if len(g) > 1]
    print(f"Near-duplicate groups (size>1): {len(multi)} covering {sum(len(g) for g in multi)} images")

    # ---- group-aware, per-class split ----------------------------------------
    rng = np.random.default_rng(args.seed)
    assign: dict[int, str] = {}
    for cname in CLASS_NAMES:
        cls_groups = [g for g in groups.values() if collections.Counter(r["class"] for r in g).most_common(1)[0][0] == cname]
        order = rng.permutation(len(cls_groups))
        total = sum(len(g) for g in cls_groups)
        n_test, n_val = args.test * total, args.val * total
        cnt = {"test": 0, "validation": 0, "train": 0}
        for idx in order:
            g = cls_groups[idx]
            split = "test" if cnt["test"] < n_test else "validation" if cnt["validation"] < n_val else "train"
            cnt[split] += len(g)
            assign[g[0]["group"]] = split
    for r in kept:
        r["split"] = assign[r["group"]]

    # ---- leakage verification (independent re-check) --------------------------
    sha_splits = collections.defaultdict(set)
    for r in kept:
        sha_splits[r["sha256"]].add(r["split"])
    exact_leaks = sum(1 for v in sha_splits.values() if len(v) > 1)
    near_leaks = 0
    split_arr = np.array([r["split"] for r in kept])
    for start in range(0, len(kept), 256):
        block = hashes[start:start + 256]
        xor = block[:, None] ^ hashes[None, :]
        dist = _POPCOUNT[xor.view(np.uint8).reshape(*xor.shape, 8)].sum(axis=2)
        rr, cc = np.nonzero(dist <= args.near_threshold)
        near_leaks += int(sum(1 for a, b in zip(rr, cc) if start + a < b and split_arr[start + a] != split_arr[b]))
    print(f"Leakage check -> exact cross-split duplicates: {exact_leaks}, near-duplicate cross-split pairs: {near_leaks}")
    assert exact_leaks == 0 and near_leaks == 0, "data leakage detected"

    # ---- 5. copy to processed -------------------------------------------------
    if PROCESSED_DIR.exists():
        for s in SPLITS:
            shutil.rmtree(PROCESSED_DIR / s, ignore_errors=True)
    for r in kept:
        dst = PROCESSED_DIR / r["split"] / r["class"]
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(RAW_DIR / r["class"] / r["filename"], dst / r["filename"])

    # ---- 6. manifest + report -------------------------------------------------
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    with open(PROCESSED_DIR / "split_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["split", "class", "filename", "sha256", "group", "width", "height"])
        for r in kept:
            w.writerow([r["split"], r["class"], r["filename"], r["sha256"], r["group"], r["width"], r["height"]])

    split_counts = {s: {c: sum(1 for r in kept if r["split"] == s and r["class"] == c) for c in CLASS_NAMES} for s in SPLITS}
    ws = np.array([r["width"] for r in kept]); hs = np.array([r["height"] for r in kept])
    report = {
        "dataset_source": "https://github.com/chandrikadeb7/Face-Mask-Detection (dataset/ folder, MIT license)",
        "source_commit": "7e500749401bad4bb338790fbdb89b58e41ef2d9",
        "raw_file_counts": raw_counts,
        "raw_total": sum(raw_counts.values()),
        "corrupted_files": corrupted,
        "decodable_total": len(records),
        "extensions": dict(collections.Counter(r["ext"] for r in records)),
        "exact_duplicates_removed": [{"class": r["class"], "file": r["filename"]} for r in exact_dups_removed],
        "cross_class_conflicts_removed": [{"class": r["class"], "file": r["filename"]} for r in conflicts_removed],
        "near_duplicate_threshold_hamming": args.near_threshold,
        "near_duplicate_groups_size_gt1": len(multi),
        "images_in_near_duplicate_groups": sum(len(g) for g in multi),
        "kept_total": len(kept),
        "kept_per_class": {c: sum(1 for r in kept if r["class"] == c) for c in CLASS_NAMES},
        "split_fractions_requested": {"train": round(1 - args.val - args.test, 2), "validation": args.val, "test": args.test},
        "split_counts": split_counts,
        "seed": args.seed,
        "leakage_check": {"exact_cross_split_duplicates": exact_leaks, "near_duplicate_cross_split_pairs": near_leaks},
        "image_size_px": {"width_min": int(ws.min()), "width_median": float(np.median(ws)), "width_max": int(ws.max()),
                           "height_min": int(hs.min()), "height_median": float(np.median(hs)), "height_max": int(hs.max()),
                           "smaller_than_64px_any_side": int(((ws < 64) | (hs < 64)).sum())},
    }
    (RESULTS_DIR / "evaluation").mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "evaluation" / "dataset_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    # sample grid figure
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 6, figsize=(14, 5))
    srng = np.random.default_rng(args.seed)
    for row, cname in enumerate(CLASS_NAMES):
        pool = [r for r in kept if r["class"] == cname]
        for col, i in enumerate(srng.choice(len(pool), 6, replace=False)):
            r = pool[int(i)]
            img = cv2.cvtColor(read_image_file(RAW_DIR / cname / r["filename"]), cv2.COLOR_BGR2RGB)
            axes[row, col].imshow(img); axes[row, col].axis("off")
            axes[row, col].set_title(f"{cname}\n{r['width']}x{r['height']}", fontsize=8)
    fig.suptitle("Random samples from the raw dataset (seed %d)" % args.seed)
    fig.tight_layout()
    (RESULTS_DIR / "samples").mkdir(parents=True, exist_ok=True)
    fig.savefig(RESULTS_DIR / "samples" / "dataset_samples.png", dpi=110)
    print(json.dumps({"kept_per_class": report["kept_per_class"], "split_counts": split_counts}, indent=2))


if __name__ == "__main__":
    main()
