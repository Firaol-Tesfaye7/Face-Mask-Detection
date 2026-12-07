"""API tests. They need models/face_mask_detectors.h5 (created by training/train.py)."""
import csv
import io

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.config import MODEL_PATH
from backend.app.main import app

pytestmark = pytest.mark.skipif(not MODEL_PATH.is_file(), reason="trained model not found")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:  # runs lifespan -> loads the model
        yield c


def _png(shape=(64, 64, 3), seed=0):
    img = np.random.default_rng(seed).integers(0, 256, shape, dtype=np.uint8)
    return cv2.imencode(".png", img)[1].tobytes()


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["model_loaded"] is True
    assert body["input_size"] == [200, 200, 3]
    assert body["classes"] == {"0": "with_mask", "1": "without_mask"}


def test_predict_valid_image_schema(client):
    r = client.post("/predict-image", files={"file": ("x.png", _png(), "image/png")})
    assert r.status_code == 200
    b = r.json()
    assert b["predicted_class"] in ("with_mask", "without_mask")
    assert 0.5 <= b["confidence"] <= 1.0          # confidence of the winning class is always >= 0.5
    assert 0.0 <= b["raw_score"] <= 1.0
    assert abs(b["confidence_percent"] - b["confidence"] * 100) < 0.01


def test_prediction_is_deterministic(client):
    data = _png(seed=5)
    a = client.post("/predict-image", files={"file": ("a.png", data, "image/png")}).json()
    b = client.post("/predict-image", files={"file": ("a.png", data, "image/png")}).json()
    assert a["raw_score"] == b["raw_score"]


def test_class_mapping_matches_score(client):
    b = client.post("/predict-image", files={"file": ("x.png", _png(seed=9), "image/png")}).json()
    assert (b["predicted_class"] == "without_mask") == (b["raw_score"] >= 0.5)


def test_rejects_non_image_content_type(client):
    r = client.post("/predict-image", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_rejects_corrupt_image(client):
    r = client.post("/predict-image", files={"file": ("a.jpg", b"definitely not a jpeg", "image/jpeg")})
    assert r.status_code == 422


def test_rejects_empty_file(client):
    r = client.post("/predict-image", files={"file": ("a.png", b"", "image/png")})
    assert r.status_code == 422


def test_rejects_too_large(client, monkeypatch):
    import backend.app.routes.prediction as route
    monkeypatch.setattr(route, "MAX_UPLOAD_BYTES", 1000)
    r = client.post("/predict-image", files={"file": ("a.png", _png((200, 200, 3)), "image/png")})
    assert r.status_code == 413


def test_missing_file_field(client):
    assert client.post("/predict-image").status_code == 422


def test_real_test_images_return_valid_predictions(client):
    """Smoke test on 6 real held-out images per class (not an accuracy test; see results/evaluation)."""
    from training.common import PROCESSED_DIR, read_manifest
    for cname in ("with_mask", "without_mask"):
        rows = [r for r in read_manifest("test") if r["class"] == cname][:6]
        for r in rows:
            p = PROCESSED_DIR / "test" / cname / r["filename"]
            mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
            resp = client.post("/predict-image", files={"file": (p.name, p.read_bytes(), mime)})
            assert resp.status_code == 200, (p.name, resp.text)


def test_model_missing_gives_503_and_degraded_health(tmp_path, monkeypatch):
    import backend.app.main as main
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "nope.h5")
    with TestClient(main.app) as c:
        h = c.get("/health").json()
        assert h["status"] == "degraded" and h["model_loaded"] is False and "not found" in h["error"]
        assert c.post("/predict-image", files={"file": ("x.png", _png(), "image/png")}).status_code == 503
