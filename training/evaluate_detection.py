"""Evaluate face detection + the detect->crop->classify pipeline on the single-face dataset images.

  python training/evaluate_detection.py --split validation   # compare detectors, TUNE the crop margin
  python training/evaluate_detection.py --split test         # final numbers with the margin chosen on validation

Images are limited to 640 px on the longest side. Each dataset image is assumed to contain (mostly) one face,
so 'detection rate' = share of images where at least one face was found. This is NOT a box-accuracy metric:
no ground-truth boxes exist for this dataset.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import CLASS_NAMES, RESULTS_DIR, ROOT, iter_split_images, preprocess_bgr  # noqa: E402
from backend.app.face_detection import FaceDetector  # noqa: E402
from backend.app.model_loader import load_model  # noqa: E402
from backend.app.pipeline import crop_with_margin  # noqa: E402
from backend.app.prediction import score_batch  # noqa: E402

MARGINS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
OUT = RESULTS_DIR / "evaluation"


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--model", default=None, help="model .h5 (default: models/face_mask_detectors.h5)"); ap.add_argument("--tag", default="", help="suffix for output files")
    ap.add_argument("--margin", type=float, default=None, help="test split: use this margin instead of the validation-chosen one")
    ap.add_argument("--max-margin", type=float, default=None, help="only margins <= this value may be chosen (all are still reported)")
    a = ap.parse_args()
    bundle, dnn = (load_model(a.model) if a.model else load_model()), FaceDetector()
    haar = cv2.CascadeClassifier(str(ROOT / "models" / "face_detector" / "haarcascade_frontalface_default.xml"))
    margins = MARGINS if a.split == "validation" else [a.margin if a.margin is not None else json.loads((OUT / f"detection_validation{a.tag}.json").read_text())["chosen_margin"]]

    n = collections.Counter(); found_dnn = collections.Counter(); found_haar = collections.Counter()
    faces_dnn = faces_haar = 0; t_dnn = t_haar = 0.0
    correct = {m: 0 for m in margins}; correct_whole = 0; per_cls_correct = {m: collections.Counter() for m in margins}; per_cls_det = collections.Counter()
    for _, y, bgr in iter_split_images(a.split):
        cname = CLASS_NAMES[y]; n[cname] += 1
        t = time.perf_counter(); boxes = dnn.detect(bgr); t_dnn += time.perf_counter() - t
        faces_dnn += len(boxes); found_dnn[cname] += bool(boxes)
        if a.split == "validation":
            t = time.perf_counter(); hb = haar.detectMultiScale(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), 1.1, 5, minSize=(30, 30)); t_haar += time.perf_counter() - t
            faces_haar += len(hb); found_haar[cname] += len(hb) > 0
        if not boxes:
            continue
        per_cls_det[cname] += 1
        top = boxes[0]  # highest-scoring face
        crops = np.stack([preprocess_bgr(crop_with_margin(bgr, top, m)) for m in margins] + [preprocess_bgr(bgr)])
        pred = (score_batch(bundle, crops) >= 0.5).astype(int)
        for m, p in zip(margins, pred[:-1]):
            correct[m] += int(p == y); per_cls_det_ok = per_cls_correct[m]; per_cls_det_ok[cname] += int(p == y)
        correct_whole += int(pred[-1] == y)

    total = sum(n.values()); det = sum(per_cls_det.values())
    res = {"split": a.split, "model": a.model or "models/face_mask_detectors.h5", "images": total, "per_class_images": dict(n), "image_limit_px": 640,
           "dnn": {"detection_rate": round(sum(found_dnn.values()) / total, 4), "per_class_detection_rate": {c: round(found_dnn[c] / n[c], 4) for c in n},
                   "faces_per_image_mean": round(faces_dnn / total, 3), "detect_ms_per_image_mean": round(t_dnn / total * 1000, 1)},
           "images_with_a_detected_face": det,
           "whole_image_accuracy_on_same_subset": round(correct_whole / det, 4),
           "margin_results": {str(m): {"accuracy_on_detected": round(correct[m] / det, 4),
                                       "per_class_accuracy": {c: round(per_cls_correct[m][c] / per_cls_det[c], 4) for c in per_cls_det}} for m in margins}}
    if a.split == "validation":
        res["haar"] = {"detection_rate": round(sum(found_haar.values()) / total, 4), "per_class_detection_rate": {c: round(found_haar[c] / n[c], 4) for c in n},
                       "faces_per_image_mean": round(faces_haar / total, 3), "detect_ms_per_image_mean": round(t_haar / total * 1000, 1),
                       "parameters": "scaleFactor 1.1, minNeighbors 5, minSize 30x30 (defaults, not tuned)"}
        allowed = [m for m in margins if a.max_margin is None or m <= a.max_margin]
        best = max(allowed, key=lambda m: (correct[m], -m))
        res["chosen_margin_rule"] = "best validation accuracy" + (f" among margins <= {a.max_margin}" if a.max_margin is not None else " over the whole grid")
        res["chosen_margin"] = best
        res["end_to_end_accuracy_counting_misses_as_errors"] = {str(m): round(correct[m] / total, 4) for m in margins}
    else:
        res["end_to_end_accuracy_counting_misses_as_errors"] = round(correct[margins[0]] / total, 4)
        res["chosen_margin"] = margins[0]
    (OUT / f"detection_{a.split}{a.tag}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
