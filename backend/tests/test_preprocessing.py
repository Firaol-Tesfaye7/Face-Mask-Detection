import cv2
import numpy as np
import pytest

from backend.app.config import IMG_SIZE
from backend.app.preprocessing import (InvalidImageError, decode_image_bytes, normalize, preprocess_bgr,
                                       preprocess_bytes, resize_to_rgb_uint8)


def _png_bytes(arr):
    ok, buf = cv2.imencode(".png", arr)
    assert ok
    return buf.tobytes()


def test_output_shape_dtype_range():
    img = np.random.default_rng(0).integers(0, 256, (123, 77, 3), dtype=np.uint8)
    out = preprocess_bytes(_png_bytes(img))
    assert out.shape == (1, IMG_SIZE, IMG_SIZE, 3)
    assert out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0


def test_bgr_to_rgb_channel_order():
    bgr = np.zeros((50, 50, 3), dtype=np.uint8)
    bgr[..., 0] = 255  # pure blue in BGR
    rgb = resize_to_rgb_uint8(bgr)
    assert rgb[0, 0].tolist() == [0, 0, 255]  # blue is the LAST channel in RGB


def test_training_and_inference_paths_are_identical():
    img = np.random.default_rng(1).integers(0, 256, (90, 140, 3), dtype=np.uint8)
    training_path = normalize(resize_to_rgb_uint8(img))   # what train.py caches + scales
    api_path = preprocess_bytes(_png_bytes(img))[0]       # what the API does
    assert np.array_equal(training_path, api_path)
    assert np.array_equal(preprocess_bgr(img), api_path)


def test_grayscale_and_alpha_inputs_become_three_channels():
    gray = np.random.default_rng(2).integers(0, 256, (60, 60), dtype=np.uint8)
    assert preprocess_bytes(_png_bytes(gray)).shape == (1, IMG_SIZE, IMG_SIZE, 3)
    bgra = np.random.default_rng(3).integers(0, 256, (60, 60, 4), dtype=np.uint8)
    assert preprocess_bytes(_png_bytes(bgra)).shape == (1, IMG_SIZE, IMG_SIZE, 3)


@pytest.mark.parametrize("bad", [b"", b"not an image", b"\x89PNG\r\n\x1a\n" + b"\x00" * 20])
def test_invalid_bytes_raise(bad):
    with pytest.raises(InvalidImageError):
        decode_image_bytes(bad)
