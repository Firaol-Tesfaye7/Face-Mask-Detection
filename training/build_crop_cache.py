"""Build detector-style face crops for fine-tuning (resumable).

For every train/validation image: run the face detector (limited to 640 px), keep the highest-scoring face and store
K crops as uint8 200x200 RGB in dataset/processed/.cache/crops_<split>.npy  (N, K, 200, 200, 3):
  train      : [whole image, margin ~U(0.05,0.20), margin ~U(0.20,0.40), margin ~U(0.40,0.70)] with small random box jitter
  validation : [whole image, margin 0.15, margin 0.30]  (fixed, used for model selection)
Images where no face is found use the whole image for every variant. Test images are never touched here.

  python training/build_crop_cache.py --split train --max-seconds 250   # re-run until it prints DONE
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from common import CLASS_TO_INDEX, PROCESSED_DIR, limit_side, read_image_file, read_manifest, resize_to_rgb_uint8  # noqa: E402
from backend.app.face_detection import FaceBox, FaceDetector  # noqa: E402
from backend.app.pipeline import crop_with_margin  # noqa: E402

CACHE = PROCESSED_DIR / ".cache"
RANGES = [None, (0.05, 0.20), (0.20, 0.40), (0.40, 0.70)]
VAL_MARGINS = [None, 0.15, 0.30]


def jitter(b: FaceBox, rng) -> FaceBox:
    cx, cy = b.x + b.w / 2 + rng.uniform(-0.05, 0.05) * b.w, b.y + b.h / 2 + rng.uniform(-0.05, 0.05) * b.h
    w, h = b.w * rng.uniform(0.9, 1.1), b.h * rng.uniform(0.9, 1.1)
    return FaceBox(int(cx - w / 2), int(cy - h / 2), int(w), int(h), b.score)


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="train", choices=["train", "validation"])
    ap.add_argument("--max-seconds", type=float, default=250); ap.add_argument("--seed", type=int, default=42); a = ap.parse_args()
    t0 = time.time(); rows = read_manifest(a.split); n = len(rows); K = len(RANGES) if a.split == "train" else len(VAL_MARGINS)
    CACHE.mkdir(parents=True, exist_ok=True)
    f, prog = CACHE / f"crops_{a.split}.npy", CACHE / f"progress_{a.split}.json"
    state = json.loads(prog.read_text()) if prog.is_file() and f.is_file() else {"next": 0, "detected": 0}
    arr = np.lib.format.open_memmap(f, mode="r+" if f.is_file() and state["next"] else "w+", dtype=np.uint8, shape=(n, K, 200, 200, 3))
    np.save(CACHE / f"labels_{a.split}.npy", np.array([CLASS_TO_INDEX[r["class"]] for r in rows], dtype=np.float32))
    det = FaceDetector()
    i = state["next"]
    while i < n and time.time() - t0 < a.max_seconds:
        r = rows[i]; bgr = limit_side(read_image_file(PROCESSED_DIR / a.split / r["class"] / r["filename"]))
        boxes = det.detect(bgr); rng = np.random.default_rng(a.seed * 100000 + i)
        state["detected"] += bool(boxes)
        for k in range(K):
            spec = RANGES[k] if a.split == "train" else VAL_MARGINS[k]
            if spec is None or not boxes:
                crop = bgr
            elif a.split == "train":
                crop = crop_with_margin(bgr, jitter(boxes[0], rng), float(rng.uniform(*spec)))
            else:
                crop = crop_with_margin(bgr, boxes[0], spec)
            arr[i, k] = resize_to_rgb_uint8(crop)
        i += 1
        if i % 50 == 0:
            arr.flush(); state["next"] = i; prog.write_text(json.dumps(state))
    arr.flush(); state["next"] = i; prog.write_text(json.dumps(state))
    print(f"{a.split}: {i}/{n} images processed, face found in {state['detected']}  ->  {'DONE' if i >= n else 'PAUSED (re-run to continue)'}")


if __name__ == "__main__":
    main()
