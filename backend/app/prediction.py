"""Runs the CNN and converts the sigmoid output into a labelled result."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from .config import CLASS_DISPLAY, CLASS_NAMES, DECISION_THRESHOLD


@dataclass(frozen=True)
class PredictionResult:
    predicted_class: str          # "with_mask" | "without_mask"
    label: str                    # "With Mask" | "Without Mask"
    confidence: float             # probability of the predicted class, 0..1
    raw_score: float              # sigmoid output = P(without_mask)
    inference_time_ms: float


def interpret_score(score: float) -> tuple[str, float]:
    """Map the sigmoid score P(without_mask) to (class_name, confidence)."""
    class_index = int(score >= DECISION_THRESHOLD)
    confidence = score if class_index == 1 else 1.0 - score
    return CLASS_NAMES[class_index], float(confidence)


def score_batch(bundle, batch: np.ndarray) -> np.ndarray:
    """Sigmoid scores for a float32 batch (N, 200, 200, 3) using the compiled predictor."""
    if bundle.predict_fn is not None:
        return bundle.predict_fn(batch)
    return bundle.model.predict(batch, verbose=0).reshape(-1)


def predict(bundle, batch: np.ndarray) -> PredictionResult:
    """Single-image prediction. `batch` has shape (1, 200, 200, 3), as produced by preprocessing."""
    start = time.perf_counter()
    score = float(score_batch(bundle, batch)[0])
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    class_name, confidence = interpret_score(score)
    return PredictionResult(
        predicted_class=class_name,
        label=CLASS_DISPLAY[class_name],
        confidence=confidence,
        raw_score=score,
        inference_time_ms=round(elapsed_ms, 2),
    )
