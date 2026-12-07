"""Latency benchmark (single machine, results are only valid for the machine they were measured on).
    python scripts/benchmark.py       ->  results/evaluation/performance.json"""
import json, os, platform, statistics as st, sys, time
from pathlib import Path
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "training"))
import cv2, numpy as np, tensorflow as tf
from fastapi.testclient import TestClient
from backend.app.face_detection import FaceDetector
from backend.app.model_loader import load_model
from backend.app.pipeline import analyze_image
from backend.app.main import app
from common import iter_split_images
from evaluate_multiface import make_collage

def timeit(f, n=20, warm=3):
    for _ in range(warm): f()
    xs = []
    for _ in range(n):
        t = time.perf_counter(); f(); xs.append((time.perf_counter() - t) * 1000)
    return {"median_ms": round(st.median(xs), 1), "mean_ms": round(st.mean(xs), 1), "p95_ms": round(sorted(xs)[int(0.95 * len(xs)) - 1], 1)}

bundle, det = load_model(), FaceDetector(); res = {"machine": {"cpu_cores": os.cpu_count(), "python": platform.python_version(), "tensorflow": tf.__version__, "opencv": cv2.__version__}}
rng = np.random.default_rng(1); pool = [(y, im) for _, y, im in iter_split_images("test") if 0.7 <= im.shape[0] / im.shape[1] <= 1.8 and min(im.shape[:2]) >= 60][:80]
res["cnn_inference"] = {}
for b in (1, 4, 8):
    x = rng.random((b, 200, 200, 3), dtype=np.float32)
    res["cnn_inference"][f"batch_{b}"] = {"model.predict": timeit(lambda: bundle.model.predict(x, verbose=0)), "compiled_tf_function": timeit(lambda: bundle.predict_fn(x))}
scene = {}
for k in (1, 3, 4):
    canvas, _ = make_collage([pool[i] for i in rng.choice(len(pool), k, replace=False)], rng); scene[k] = canvas
crowd = cv2.resize(cv2.imread(str(ROOT / "dataset/raw/with_mask/with_mask376.jpg")), (960, 540))
small = cv2.resize(scene[3], (640, 360))
res["face_detector_only"] = {"640x360": timeit(lambda: det.detect(small)), "960x540": timeit(lambda: det.detect(scene[3]))}
saved_fn = bundle.predict_fn; res["pipeline"] = {}
for name, img in (("1_face_960x540", scene[1]), ("3_faces_960x540", scene[3]), ("4_faces_960x540", scene[4]), ("crowd_960x540", crowd)):
    n_faces = analyze_image(bundle, det, img, 0.5)["summary"]["total"]
    fast = timeit(lambda: analyze_image(bundle, det, img, 0.5)); bundle.predict_fn = None
    slow = timeit(lambda: analyze_image(bundle, det, img, 0.5)); bundle.predict_fn = saved_fn
    res["pipeline"][name] = {"faces_found": n_faces, "optimised_compiled": fast, "unoptimised_model_predict": slow}
with TestClient(app) as c:
    jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    res["http"] = {"frame_640x360_jpeg_kb": round(len(jpg) / 1024, 1),
                   "POST /detect-faces (in-process TestClient)": timeit(lambda: c.post("/detect-faces", files={"file": ("f.jpg", jpg, "image/jpeg")}).raise_for_status(), n=30)}
    p = cv2.imencode(".jpg", pool[0][1])[1].tobytes()
    res["http"]["POST /predict-image (in-process TestClient)"] = timeit(lambda: c.post("/predict-image", files={"file": ("f.jpg", p, "image/jpeg")}).raise_for_status(), n=30)
(ROOT / "results/evaluation/performance.json").write_text(json.dumps(res, indent=2)); print(json.dumps(res, indent=1))
