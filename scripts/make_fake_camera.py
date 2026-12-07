"""Builds a 3-face test scene from TEST-split images and a short .y4m video of it, which Chromium can use as a fake webcam:
    python scripts/make_fake_camera.py [OUT_DIR]      (needs ffmpeg; default OUT_DIR = /tmp)
Faces are chosen so that the pipeline handles them correctly, so this verifies the webcam PLUMBING (camera -> frames -> API ->
overlay -> counters). It is not an accuracy measurement."""
import os, subprocess, sys
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "training"))
import cv2, numpy as np
from backend.app.face_detection import FaceDetector
from backend.app.model_loader import load_model
from backend.app.pipeline import analyze_image
from common import CLASS_NAMES, iter_split_images

out = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp"); bundle, det = load_model(), FaceDetector(); picks = {"with_mask": [], "without_mask": []}
for _, y, im in iter_split_images("test"):
    c = CLASS_NAMES[y]
    if len(picks[c]) >= 2 or not (0.7 <= im.shape[0] / im.shape[1] <= 1.6 and min(im.shape[:2]) >= 120): continue
    r = analyze_image(bundle, det, im, 0.5)
    if r["summary"]["total"] == 1 and r["faces"][0]["predicted_class"] == c and r["faces"][0]["confidence"] > 0.95: picks[c].append(im)
tiles = [picks["with_mask"][0], picks["without_mask"][0], picks["with_mask"][1]]
canvas = np.full((480, 640, 3), 205, np.uint8)
def put(im, x, y, h=215):
    w = round(im.shape[1] * h / im.shape[0]); canvas[y:y + h, x:x + w] = cv2.resize(im, (w, h), interpolation=cv2.INTER_AREA)
put(tiles[0], 40, 20); put(tiles[1], 360, 20); put(tiles[2], 200, 250)
res = analyze_image(bundle, det, canvas, 0.5)
print("scene check:", res["summary"], [(f["label"], f["confidence_percent"]) for f in res["faces"]])
cv2.imwrite(str(out / "fake_camera_scene.png"), canvas)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-i", str(out / "fake_camera_scene.png"), "-t", "6", "-r", "10", "-pix_fmt", "yuv420p", str(out / "fake_camera.y4m")], check=True)
print("wrote", out / "fake_camera.y4m")
