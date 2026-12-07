"""Tests for face detection, the multi-face pipeline and POST /detect-faces (need both models)."""
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.config import DETECTOR_WEIGHTS, MODEL_PATH
from backend.app.face_detection import DetectorLoadError, FaceBox, FaceDetector
from backend.app.main import app
from backend.app.pipeline import crop_with_margin

pytestmark = pytest.mark.skipif(not (MODEL_PATH.is_file() and DETECTOR_WEIGHTS.is_file()), reason="models not found")


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:
        yield c


def _jpg(img):
    return cv2.imencode(".jpg", img)[1].tobytes()


def _test_images(cls, n):
    from training.common import PROCESSED_DIR, read_image_file, read_manifest
    rows = [r for r in read_manifest("test") if r["class"] == cls][:n]
    return [read_image_file(PROCESSED_DIR / "test" / cls / r["filename"]) for r in rows]


def _row(images, height=300):
    parts = []
    for im in images:
        h, w = im.shape[:2]
        parts.append(cv2.resize(im, (max(1, round(w * height / h)), height)))
    return np.hstack(parts)


def test_health_reports_detector(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["face_detector_loaded"] is True and "SSD" in h["face_detector"]


def test_detect_schema_single_face(client):
    img = _test_images("without_mask", 1)[0]
    r = client.post("/detect-faces", files={"file": ("a.jpg", _jpg(img), "image/jpeg")})
    assert r.status_code == 200
    b = r.json()
    assert b["image"] == {"width": img.shape[1], "height": img.shape[0]}
    assert b["summary"]["total"] == len(b["faces"]) == b["summary"]["with_mask"] + b["summary"]["without_mask"]
    assert {"detection", "classification", "total"} <= set(b["timing_ms"])
    for f in b["faces"]:
        bx = f["box"]
        assert 0 <= bx["x"] and 0 <= bx["y"] and bx["x"] + bx["width"] <= b["image"]["width"] and bx["y"] + bx["height"] <= b["image"]["height"]
        assert f["predicted_class"] in ("with_mask", "without_mask") and 0.5 <= f["confidence"] <= 1.0 and 0.5 <= f["detection_score"] <= 1.0


def test_multiple_faces_are_found_separately(client):
    img = _row(_test_images("without_mask", 3))
    b = client.post("/detect-faces", files={"file": ("g.jpg", _jpg(img), "image/jpeg")}).json()
    assert b["summary"]["total"] >= 2
    centres = sorted(f["box"]["x"] + f["box"]["width"] / 2 for f in b["faces"])
    assert len(set(int(c // (img.shape[1] / 3)) for c in centres)) >= 2   # faces come from different thirds of the image


def _grid(images, height=260):
    """2x2 group photo. (Very wide rows, about 4:1, lose faces because the detector squashes images to a square;
    masked faces are also found less reliably than unmasked ones. Both are documented limitations.)"""
    ims = [cv2.resize(im, (max(1, round(im.shape[1] * height / im.shape[0])), height)) for im in images]
    w = max(i.shape[1] for i in ims)
    ims = [cv2.copyMakeBorder(i, 0, 0, 0, w - i.shape[1], cv2.BORDER_CONSTANT, value=(215, 215, 215)) for i in ims]
    return np.vstack([np.hstack(ims[:2]), np.hstack(ims[2:])])


def test_mixed_group_classes(client):
    img = _grid(_test_images("with_mask", 2) + _test_images("without_mask", 2))
    b = client.post("/detect-faces", files={"file": ("g.jpg", _jpg(img), "image/jpeg")}).json()
    assert b["summary"]["total"] >= 2 and b["summary"]["with_mask"] + b["summary"]["without_mask"] == b["summary"]["total"]


def test_image_without_faces_returns_empty_list(client):
    r = client.post("/detect-faces", files={"file": ("g.jpg", _jpg(np.full((300, 400, 3), 128, np.uint8)), "image/jpeg")})
    assert r.status_code == 200 and r.json()["faces"] == [] and r.json()["summary"]["total"] == 0


def test_higher_threshold_never_adds_faces(client):
    img = _row(_test_images("without_mask", 3))
    lo = client.post("/detect-faces?threshold=0.3", files={"file": ("g.jpg", _jpg(img), "image/jpeg")}).json()["summary"]["total"]
    hi = client.post("/detect-faces?threshold=0.95", files={"file": ("g.jpg", _jpg(img), "image/jpeg")}).json()["summary"]["total"]
    assert hi <= lo


def test_threshold_out_of_range_is_rejected(client):
    r = client.post("/detect-faces?threshold=0.01", files={"file": ("g.jpg", _jpg(np.zeros((50, 50, 3), np.uint8)), "image/jpeg")})
    assert r.status_code == 422


def test_detect_error_cases(client, monkeypatch):
    assert client.post("/detect-faces", files={"file": ("a.txt", b"hi", "text/plain")}).status_code == 415
    assert client.post("/detect-faces", files={"file": ("a.jpg", b"not an image", "image/jpeg")}).status_code == 422
    assert client.post("/detect-faces", files={"file": ("a.jpg", b"", "image/jpeg")}).status_code == 422
    assert client.post("/detect-faces").status_code == 422
    import backend.app.routes.prediction as route
    monkeypatch.setattr(route, "MAX_UPLOAD_BYTES", 500)
    assert client.post("/detect-faces", files={"file": ("a.png", cv2.imencode(".png", np.random.default_rng(0).integers(0, 255, (100, 100, 3), dtype=np.uint8))[1].tobytes(), "image/png")}).status_code == 413


def test_missing_detector_gives_503_but_whole_image_mode_still_works(client):
    saved = client.app.state.face_detector
    client.app.state.face_detector = None
    try:
        assert client.get("/health").json()["status"] == "degraded"
        assert client.post("/detect-faces", files={"file": ("a.jpg", _jpg(np.zeros((60, 60, 3), np.uint8)), "image/jpeg")}).status_code == 503
        assert client.post("/predict-image", files={"file": ("a.jpg", _jpg(np.zeros((60, 60, 3), np.uint8)), "image/jpeg")}).status_code == 200
    finally:
        client.app.state.face_detector = saved


def test_detector_load_error_for_missing_files(tmp_path):
    with pytest.raises(DetectorLoadError):
        FaceDetector(tmp_path / "x.prototxt", tmp_path / "y.caffemodel")


def test_crop_with_margin_is_clipped_to_image():
    img = np.zeros((100, 200, 3), np.uint8)
    assert crop_with_margin(img, FaceBox(10, 10, 50, 50, 0.9), 0.0).shape[:2] == (50, 50)
    assert crop_with_margin(img, FaceBox(0, 0, 50, 50, 0.9), 0.5).shape[:2] == (75, 75)     # no negative start
    assert crop_with_margin(img, FaceBox(150, 60, 50, 40, 0.9), 1.0).shape[:2] == (80, 100)  # clipped at the border
