"""Central configuration. Single source of truth for paths, image size and class mapping.

The training scripts and the API both import from here, so the preprocessing
settings and the label mapping cannot silently diverge.
"""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# --- Model -------------------------------------------------------------------
MODEL_PATH = Path(os.environ.get("MODEL_PATH", PROJECT_ROOT / "models" / "face_mask_detectors.h5"))

# --- Image preprocessing (must match training) -------------------------------
IMG_SIZE = 200          # model input is IMG_SIZE x IMG_SIZE x 3 (RGB)
CHANNELS = 3
PIXEL_SCALE = 255.0     # pixels are scaled from [0, 255] to [0, 1]

# --- Face detector (100% milestone) ------------------------------------------
FACE_DETECTOR_DIR = Path(os.environ.get("FACE_DETECTOR_DIR", PROJECT_ROOT / "models" / "face_detector"))
DETECTOR_PROTO = FACE_DETECTOR_DIR / "deploy.prototxt"
DETECTOR_WEIGHTS = FACE_DETECTOR_DIR / "res10_300x300_ssd_iter_140000.caffemodel"
DETECTION_THRESHOLD = 0.5   # minimum detector confidence for a face
MIN_FACE_PIXELS = 20        # ignore detections smaller than this (width or height)
FACE_MARGIN = 0.40          # context added around each detected face before classification (tuned on validation data)
MAX_FACES = 20              # safety limit per image

# --- Class mapping -----------------------------------------------------------
# The model has ONE sigmoid output = P(class index 1) = P(without_mask).
#   output < 0.5  -> class 0 -> with_mask
#   output >= 0.5 -> class 1 -> without_mask
CLASS_NAMES = ("with_mask", "without_mask")
CLASS_DISPLAY = {"with_mask": "With Mask", "without_mask": "Without Mask"}
DECISION_THRESHOLD = 0.5

# --- API ---------------------------------------------------------------------
MAX_UPLOAD_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "5")) * 1024 * 1024
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp", "image/bmp"}
CORS_ORIGINS = [
    o.strip()
    for o in os.environ.get("CORS_ORIGINS", "http://localhost:3000,http://127.0.0.1:3000").split(",")
    if o.strip()
]
