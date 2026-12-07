"""Face localisation with OpenCV's ResNet-10 SSD face detector (Caffe model, runs on the CPU via cv2.dnn)."""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import DETECTION_THRESHOLD, DETECTOR_PROTO, DETECTOR_WEIGHTS, MIN_FACE_PIXELS

logger = logging.getLogger("face_mask.detector")


class DetectorLoadError(RuntimeError):
    """Raised when the face-detector files are missing or unreadable."""


@dataclass(frozen=True)
class FaceBox:
    x: int
    y: int
    w: int
    h: int
    score: float


class FaceDetector:
    def __init__(self, proto: Path = DETECTOR_PROTO, weights: Path = DETECTOR_WEIGHTS):
        for f in (proto, weights):
            if not Path(f).is_file():
                raise DetectorLoadError(f"Face detector file not found: {f}")
        try:
            self.net = cv2.dnn.readNetFromCaffe(str(proto), str(weights))
        except cv2.error as exc:
            raise DetectorLoadError(f"Could not load the face detector: {exc}") from exc
        self._lock = threading.Lock()  # cv2.dnn networks are not thread-safe
        self.name = "OpenCV ResNet-10 SSD (res10_300x300)"

    def detect(self, bgr: np.ndarray, threshold: float = DETECTION_THRESHOLD, min_size: int = MIN_FACE_PIXELS) -> list[FaceBox]:
        """Return face boxes (pixel coordinates in `bgr`), highest score first."""
        h, w = bgr.shape[:2]
        blob = cv2.dnn.blobFromImage(cv2.resize(bgr, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0))
        with self._lock:
            self.net.setInput(blob)
            out = self.net.forward()
        boxes, scores = [], []
        for i in range(out.shape[2]):
            conf = float(out[0, 0, i, 2])
            if conf < threshold:
                continue
            x1, y1, x2, y2 = (out[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
            x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
            if (x2 - x1) < min_size or (y2 - y1) < min_size:
                continue
            boxes.append([int(x1), int(y1), int(x2 - x1), int(y2 - y1)])
            scores.append(conf)
        if not boxes:
            return []
        keep = cv2.dnn.NMSBoxes(boxes, scores, threshold, 0.4)
        result = [FaceBox(*boxes[int(k)], scores[int(k)]) for k in np.array(keep).reshape(-1)]
        return sorted(result, key=lambda b: -b.score)


def load_detector() -> FaceDetector:
    det = FaceDetector()
    logger.info("Loaded face detector: %s", det.name)
    return det
