"""Live check against a RUNNING server:  python backend/tests/live_api_check.py [--url http://127.0.0.1:8000] [--n 25]
Sends real held-out test images over HTTP, compares API scores with the offline evaluation
(results/evaluation/test_predictions.csv) and records error-case status codes."""
import argparse
import csv
import json
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser(); ap.add_argument("--url", default="http://127.0.0.1:8000"); ap.add_argument("--n", type=int, default=25)
a = ap.parse_args()

offline = {r["file"]: r for r in csv.DictReader(open(ROOT / "results/evaluation/test_predictions.csv"))}
out = {"url": a.url, "health": httpx.get(f"{a.url}/health", timeout=30).json(), "per_class": {}, "error_cases": {}}
max_diff = 0.0
for cname in ("with_mask", "without_mask"):
    files = [f for f, r in offline.items() if r["true"] == cname][: a.n]
    correct, rows = 0, []
    for f in files:
        p = ROOT / f
        mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        r = httpx.post(f"{a.url}/predict-image", files={"file": (p.name, p.read_bytes(), mime)}, timeout=60)
        assert r.status_code == 200, (f, r.text)
        b = r.json(); ok = b["predicted_class"] == cname; correct += ok
        diff = abs(b["raw_score"] - float(offline[f]["raw_score_P_without_mask"])); max_diff = max(max_diff, diff)
        rows.append({"file": p.name, "predicted": b["predicted_class"], "confidence_percent": b["confidence_percent"], "correct": ok, "ms": b["inference_time_ms"]})
    out["per_class"][cname] = {"sent": len(files), "correct": correct, "samples": rows[:5]}
out["max_abs_score_diff_api_vs_offline_eval"] = max_diff
tiny = b"\x89PNG"
cases = {
    "text/plain file": ("a.txt", b"hello", "text/plain"),
    "corrupt jpeg": ("a.jpg", b"not really a jpeg", "image/jpeg"),
    "empty png": ("a.png", b"", "image/png"),
    "truncated png header": ("a.png", tiny, "image/png"),
    "6 MB file": ("big.jpg", b"\xff\xd8" + b"0" * (6 * 1024 * 1024), "image/jpeg"),
}
for name, (fn, data, mime) in cases.items():
    r = httpx.post(f"{a.url}/predict-image", files={"file": (fn, data, mime)}, timeout=60)
    out["error_cases"][name] = {"status": r.status_code, "detail": r.json().get("detail")}
r = httpx.post(f"{a.url}/predict-image", timeout=30); out["error_cases"]["no file field"] = {"status": r.status_code}
r = httpx.options(f"{a.url}/predict-image", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
out["cors_preflight_localhost_3000"] = {"status": r.status_code, "allow_origin": r.headers.get("access-control-allow-origin")}
# ---- 100% milestone: POST /detect-faces over real HTTP ----
det = {"per_class": {}, "error_cases": {}}
for cname in ("with_mask", "without_mask"):
    files = [f for f, r in offline.items() if r["true"] == cname][: a.n]
    found = ok = 0
    for f in files:
        p = ROOT / f; mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
        r = httpx.post(f"{a.url}/detect-faces", files={"file": (p.name, p.read_bytes(), mime)}, timeout=60); assert r.status_code == 200, (f, r.text)
        faces = r.json()["faces"]
        if faces: found += 1; ok += faces[0]["predicted_class"] == cname
    det["per_class"][cname] = {"sent": len(files), "images_with_a_face_found": found, "top_face_classified_correctly": ok}
scene = ROOT / "results/samples/fake_camera_scene.png"
r = httpx.post(f"{a.url}/detect-faces", files={"file": (scene.name, scene.read_bytes(), "image/png")}, timeout=60).json()
det["three_face_scene"] = {"summary": r["summary"], "faces": [(f["label"], f["confidence_percent"]) for f in r["faces"]], "timing_ms": r["timing_ms"]}
for name, (fn, data, mime) in cases.items():
    r = httpx.post(f"{a.url}/detect-faces", files={"file": (fn, data, mime)}, timeout=60); det["error_cases"][name] = r.status_code
r = httpx.post(f"{a.url}/detect-faces?threshold=0.01", files={"file": ("a.png", scene.read_bytes(), "image/png")}, timeout=60); det["error_cases"]["threshold 0.01 (out of range)"] = r.status_code
r = httpx.options(f"{a.url}/detect-faces", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"}); det["cors_preflight"] = {"status": r.status_code, "allow_origin": r.headers.get("access-control-allow-origin")}
out["detect_faces"] = det
(ROOT / "results/api_tests/live_api_results.json").write_text(json.dumps(out, indent=2))
print(json.dumps({k: v for k, v in out.items() if k not in ("health", "per_class", "error_cases")}, indent=2)[:3500]); print("whole-image mode:", {c: (v["correct"], v["sent"]) for c, v in out["per_class"].items()}); print("health:", out["health"]["status"], out["health"]["model_loaded"])
