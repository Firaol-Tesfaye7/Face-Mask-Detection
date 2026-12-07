"""Shared helpers for the training scripts. Imports the backend config/preprocessing
so training and the API use exactly the same code."""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.app.config import CLASS_NAMES, IMG_SIZE, MODEL_PATH  # noqa: E402,F401
from backend.app.preprocessing import (  # noqa: E402,F401
    InvalidImageError,
    normalize,
    preprocess_bgr,
    read_image_file,
    resize_to_rgb_uint8,
)

RAW_DIR = ROOT / "dataset" / "raw"
PROCESSED_DIR = ROOT / "dataset" / "processed"
MANIFEST_PATH = PROCESSED_DIR / "split_manifest.csv"
RESULTS_DIR = ROOT / "results"
SPLITS = ("train", "validation", "test")
CLASS_TO_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}


def read_manifest(split: str | None = None) -> list[dict]:
    """Rows of the split manifest (only images that were kept)."""
    if not MANIFEST_PATH.is_file():
        raise FileNotFoundError(f"{MANIFEST_PATH} not found. Run `python training/prepare_dataset.py` first.")
    with open(MANIFEST_PATH, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r["split"] in SPLITS]
    return [r for r in rows if split is None or r["split"] == split]


def load_split_uint8(split: str):
    """Load a split into memory as uint8 RGB (N, 200, 200, 3) + int labels (N,)."""
    rows = read_manifest(split)
    x = np.empty((len(rows), IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    y = np.empty((len(rows),), dtype=np.float32)
    paths = []
    for i, r in enumerate(rows):
        p = PROCESSED_DIR / split / r["class"] / r["filename"]
        x[i] = resize_to_rgb_uint8(read_image_file(p))
        y[i] = CLASS_TO_INDEX[r["class"]]
        paths.append(str(p.relative_to(ROOT)))
    return x, y, paths


MAX_SIDE = 640   # evaluation images are limited to this longest side (typical webcam / phone-preview size)


def limit_side(bgr, max_side: int = MAX_SIDE):
    import cv2
    h, w = bgr.shape[:2]
    s = max(h, w)
    if s <= max_side:
        return bgr
    k = max_side / s
    return cv2.resize(bgr, (max(1, round(w * k)), max(1, round(h * k))), interpolation=cv2.INTER_AREA)


def iter_split_images(split: str):
    """Stream (relative path, class index, BGR image limited to MAX_SIDE) one at a time (memory safe)."""
    for r in read_manifest(split):
        p = PROCESSED_DIR / split / r["class"] / r["filename"]
        yield str(p.relative_to(ROOT)), CLASS_TO_INDEX[r["class"]], limit_side(read_image_file(p))
