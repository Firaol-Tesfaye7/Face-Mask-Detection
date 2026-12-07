"""Image preprocessing shared by training, evaluation and the API.

Pipeline (identical everywhere):
    bytes/file -> decode (OpenCV, BGR uint8) -> resize to 200x200 (INTER_AREA)
               -> BGR to RGB -> float32 / 255.0

Images are resized directly to 200x200 (aspect ratio is not preserved) because
the dataset consists of face crops. The model expects a face image as input.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .config import CHANNELS, IMG_SIZE, PIXEL_SCALE


class InvalidImageError(ValueError):
    """Raised when bytes/file cannot be decoded as an image."""


def decode_image_bytes(data: bytes) -> np.ndarray:
    """Decode raw image bytes to a BGR uint8 array (alpha dropped, gray -> 3 ch)."""
    if not data:
        raise InvalidImageError("The uploaded file is empty.")
    buf = np.frombuffer(data, dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise InvalidImageError("The file could not be decoded as an image.")
    return img


def read_image_file(path: str | Path) -> np.ndarray:
    """Read an image file to BGR uint8. Uses np.fromfile so Unicode paths work on Windows."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError as exc:
        raise InvalidImageError(f"Cannot read file: {path}") from exc
    return decode_image_bytes(data.tobytes())


def resize_to_rgb_uint8(bgr: np.ndarray) -> np.ndarray:
    """Resize to IMG_SIZE x IMG_SIZE and convert BGR -> RGB. Returns uint8 (H, W, 3)."""
    resized = cv2.resize(bgr, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)


def normalize(rgb_uint8: np.ndarray) -> np.ndarray:
    """Scale uint8 pixels in [0, 255] to float32 in [0, 1]."""
    return rgb_uint8.astype(np.float32) / PIXEL_SCALE


def preprocess_bgr(bgr: np.ndarray) -> np.ndarray:
    """Full pipeline for one decoded image. Returns float32 (IMG_SIZE, IMG_SIZE, 3) in [0, 1]."""
    return normalize(resize_to_rgb_uint8(bgr))


def preprocess_bytes(data: bytes) -> np.ndarray:
    """Bytes -> model-ready batch of shape (1, IMG_SIZE, IMG_SIZE, 3)."""
    return preprocess_bgr(decode_image_bytes(data))[np.newaxis, ...]


def expected_input_shape() -> tuple[int, int, int]:
    return (IMG_SIZE, IMG_SIZE, CHANNELS)
