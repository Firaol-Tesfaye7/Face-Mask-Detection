"""Loads and verifies the trained Keras model."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable
from pathlib import Path

from .config import IMG_SIZE, MODEL_PATH

logger = logging.getLogger("face_mask.model")


class ModelLoadError(RuntimeError):
    """Raised when the model file is missing, unreadable or incompatible."""


@dataclass
class ModelBundle:
    model: object
    path: Path
    input_shape: tuple
    output_shape: tuple
    output_activation: str
    parameters: int
    layers: list[str] = field(default_factory=list)
    predict_fn: Callable | None = None   # compiled (tf.function) batch predictor, see make_predict_fn


def make_predict_fn(model):
    """Return a function (N,200,200,3) float32 -> (N,) scores, compiled with tf.function.

    About 13x faster than model.predict() for a single image on one CPU core (4.2 ms vs 56.9 ms in
    results/evaluation/performance.json) with identical output, because model.predict() adds large per-call overhead.
    """
    import numpy as np
    import tensorflow as tf

    compiled = tf.function(lambda t: model(t, training=False),
                           input_signature=[tf.TensorSpec([None, IMG_SIZE, IMG_SIZE, 3], tf.float32)])

    def predict_fn(batch):
        return compiled(tf.convert_to_tensor(batch, dtype=tf.float32)).numpy().reshape(-1)

    predict_fn(np.zeros((1, IMG_SIZE, IMG_SIZE, 3), dtype=np.float32))  # warm-up: trace once at start-up
    return predict_fn


def load_model(path: Path | str = MODEL_PATH) -> ModelBundle:
    path = Path(path)
    if not path.is_file():
        raise ModelLoadError(
            f"Model file not found: {path}. Train it with `python training/train.py` "
            "or set the MODEL_PATH environment variable."
        )
    try:
        import keras  # imported lazily so that importing this module stays cheap

        model = keras.models.load_model(str(path), compile=False)
    except Exception as exc:  # noqa: BLE001 - surface any loader failure clearly
        raise ModelLoadError(f"Could not load model '{path.name}': {exc}") from exc

    in_shape = tuple(model.input_shape)
    out_shape = tuple(model.output_shape)
    expected_in = (None, IMG_SIZE, IMG_SIZE, 3)
    if in_shape != expected_in:
        raise ModelLoadError(f"Unexpected model input shape {in_shape}; expected {expected_in}.")
    if out_shape != (None, 1):
        raise ModelLoadError(f"Unexpected model output shape {out_shape}; expected (None, 1).")

    activation = getattr(model.layers[-1], "activation", None)
    activation_name = getattr(activation, "__name__", str(activation))
    if activation_name != "sigmoid":
        raise ModelLoadError(f"Final layer activation is '{activation_name}', expected 'sigmoid'.")

    predict_fn = make_predict_fn(model)

    bundle = ModelBundle(
        model=model,
        path=path,
        input_shape=in_shape,
        output_shape=out_shape,
        output_activation=activation_name,
        parameters=int(model.count_params()),
        layers=[layer.name for layer in model.layers],
        predict_fn=predict_fn,
    )
    logger.info("Loaded %s (%d parameters)", path.name, bundle.parameters)
    return bundle
