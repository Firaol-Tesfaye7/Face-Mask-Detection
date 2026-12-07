"""Detect faces -> crop each face -> classify all crops in one batch."""
from __future__ import annotations

import threading
import time

import numpy as np

from .config import CLASS_DISPLAY, FACE_MARGIN, MAX_FACES
from .face_detection import FaceBox, FaceDetector
from .prediction import interpret_score, score_batch
from .preprocessing import preprocess_bgr

_infer_lock = threading.Lock()


def crop_with_margin(bgr: np.ndarray, box: FaceBox, margin: float = FACE_MARGIN) -> np.ndarray:
    """Crop the face and add `margin` (fraction of width/height) of context on every side."""
    h, w = bgr.shape[:2]
    dx, dy = int(round(box.w * margin)), int(round(box.h * margin))
    x1, y1 = max(0, box.x - dx), max(0, box.y - dy)
    x2, y2 = min(w, box.x + box.w + dx), min(h, box.y + box.h + dy)
    return bgr[y1:y2, x1:x2]


def analyze_image(bundle, detector: FaceDetector, bgr: np.ndarray, threshold: float, margin: float = FACE_MARGIN,
                  max_faces: int = MAX_FACES) -> dict:
    """Full pipeline for one decoded image. Returns a JSON-serialisable dict."""
    t0 = time.perf_counter()
    h, w = bgr.shape[:2]
    with _infer_lock:
        boxes = detector.detect(bgr, threshold)[:max_faces]
        t1 = time.perf_counter()
        scores = np.array([])
        if boxes:
            batch = np.stack([preprocess_bgr(crop_with_margin(bgr, b, margin)) for b in boxes])
            scores = score_batch(bundle, batch)
        t2 = time.perf_counter()

    faces = []
    for b, s in zip(boxes, scores):
        cls, conf = interpret_score(float(s))
        faces.append({
            "box": {"x": b.x, "y": b.y, "width": b.w, "height": b.h},
            "detection_score": round(b.score, 4),
            "predicted_class": cls,
            "label": CLASS_DISPLAY[cls],
            "confidence": round(conf, 6),
            "confidence_percent": round(conf * 100, 2),
            "raw_score": round(float(s), 6),
        })
    n_mask = sum(f["predicted_class"] == "with_mask" for f in faces)
    return {
        "image": {"width": w, "height": h},
        "faces": faces,
        "summary": {"total": len(faces), "with_mask": n_mask, "without_mask": len(faces) - n_mask},
        "timing_ms": {"detection": round((t1 - t0) * 1000, 1), "classification": round((t2 - t1) * 1000, 1),
                       "total": round((t2 - t0) * 1000, 1)},
    }
