"""Multi-face evaluation on SYNTHETIC collages built from TEST-split images, plus qualitative examples.

Each collage places k = 2, 3 or 4 test images side by side on a 960x540 neutral background; the pasted rectangles are the
known face locations and the image labels are the ground truth. A rectangle counts as 'detected' if a detection's centre lies
inside it. Detections whose centre is outside every rectangle are 'false detections'; extra detections inside an already
matched rectangle are 'duplicates'.  Collages are an artificial scene (no real background, no overlap, frontal crops).

  python training/evaluate_multiface.py [--model M --margin 0.4 --tag _v2] [--examples]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import CLASS_NAMES, RESULTS_DIR, ROOT, RAW_DIR, iter_split_images, limit_side, read_image_file  # noqa: E402
from backend.app.face_detection import FaceDetector  # noqa: E402
from backend.app.model_loader import load_model  # noqa: E402
from backend.app.pipeline import analyze_image  # noqa: E402

W, H, TARGET_H = 960, 540, 300
COL = {"with_mask": (92, 107, 15), "without_mask": (26, 84, 180)}  # BGR: teal, amber-red


def draw(img, faces):
    out = img.copy(); s = max(1, round(img.shape[1] / 640))
    for f in faces:
        b = f["box"]; c = COL[f["predicted_class"]]
        cv2.rectangle(out, (b["x"], b["y"]), (b["x"] + b["width"], b["y"] + b["height"]), c, 2 * s)
        txt = f"{f['label']} {f['confidence_percent']:.0f}%"
        (tw, th), _ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, s)
        y0 = max(th + 6, b["y"])
        cv2.rectangle(out, (b["x"], y0 - th - 6), (b["x"] + tw + 6, y0), c, -1)
        cv2.putText(out, txt, (b["x"] + 3, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, (255, 255, 255), s, cv2.LINE_AA)
    return out


def make_collage(items, rng):
    k = len(items); canvas = np.full((H, W, 3), 215, np.uint8); rects = []; cell = W // k
    for j, (y, im) in enumerate(items):
        h, w = im.shape[:2]; sc = min(TARGET_H / h, (cell - 40) / w); nw, nh = max(1, round(w * sc)), max(1, round(h * sc))
        small = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
        x0 = j * cell + (cell - nw) // 2; y0 = int((H - nh) / 2 + rng.integers(-40, 41)); y0 = min(max(0, y0), H - nh)
        canvas[y0:y0 + nh, x0:x0 + nw] = small; rects.append((x0, y0, nw, nh, y))
    return canvas, rects


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--model", default=None); ap.add_argument("--margin", type=float, default=0.4)
    ap.add_argument("--tag", default=""); ap.add_argument("--n", type=int, default=50, help="collages per k"); ap.add_argument("--examples", action="store_true")
    a = ap.parse_args()
    bundle = load_model(a.model) if a.model else load_model(); det = FaceDetector()
    pool = [(y, im) for _, y, im in iter_split_images("test") if 0.7 <= im.shape[0] / im.shape[1] <= 1.8 and min(im.shape[:2]) >= 60]
    rng = np.random.default_rng(7); res = {"model": a.model or "models/face_mask_detectors.h5", "margin": a.margin, "pool_images": len(pool), "by_k": {}}
    tot = dict(faces=0, detected=0, correct=0, false_det=0, dup=0, collages=0); per = {c: [0, 0] for c in CLASS_NAMES}; saved = 0
    for k in (2, 3, 4):
        t = dict(faces=0, detected=0, correct=0, false_det=0, dup=0)
        for n in range(a.n):
            idx = rng.choice(len(pool), k, replace=False); canvas, rects = make_collage([pool[i] for i in idx], rng)
            out = analyze_image(bundle, det, canvas, 0.5, a.margin); used = set()
            for (x, y, w, h, lab) in rects:
                t["faces"] += 1; per[CLASS_NAMES[lab]][0] += 1
                cands = [(i, f) for i, f in enumerate(out["faces"]) if i not in used and x <= f["box"]["x"] + f["box"]["width"] / 2 <= x + w and y <= f["box"]["y"] + f["box"]["height"] / 2 <= y + h]
                if cands:
                    i, f = max(cands, key=lambda c: c[1]["detection_score"]); used.add(i); t["detected"] += 1
                    ok = f["predicted_class"] == CLASS_NAMES[lab]; t["correct"] += ok; per[CLASS_NAMES[lab]][1] += ok
            for i, f in enumerate(out["faces"]):
                if i in used: continue
                cx, cy = f["box"]["x"] + f["box"]["width"] / 2, f["box"]["y"] + f["box"]["height"] / 2
                inside = any(x <= cx <= x + w and y <= cy <= y + h for (x, y, w, h, _) in rects)
                t["dup" if inside else "false_det"] += 1
            if a.examples and saved < 3 and k >= 3 and n < 1:
                (RESULTS_DIR / "samples").mkdir(exist_ok=True)
                cv2.imwrite(str(RESULTS_DIR / "samples" / f"multiface_collage_{k}faces.png"), draw(canvas, out["faces"])); saved += 1
        res["by_k"][str(k)] = {**t, "collages": a.n, "recall": round(t["detected"] / t["faces"], 4), "accuracy_on_detected": round(t["correct"] / max(t["detected"], 1), 4),
                                "end_to_end_accuracy": round(t["correct"] / t["faces"], 4), "false_detections_per_collage": round(t["false_det"] / a.n, 3)}
        for key in ("faces", "detected", "correct", "false_det", "dup"): tot[key] += t[key]
        tot["collages"] += a.n
    res["overall"] = {**tot, "recall": round(tot["detected"] / tot["faces"], 4), "accuracy_on_detected": round(tot["correct"] / tot["detected"], 4),
                       "end_to_end_accuracy": round(tot["correct"] / tot["faces"], 4), "false_detections_per_collage": round(tot["false_det"] / tot["collages"], 3),
                       "per_class_recall": {c: round(per[c][1] / per[c][0], 4) if False else None for c in per}}
    res["overall"].pop("per_class_recall")
    (RESULTS_DIR / "evaluation" / f"multiface{a.tag}.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({"margin": a.margin, "overall": res["overall"], "by_k": {k: {x: v[x] for x in ("recall", "accuracy_on_detected", "end_to_end_accuracy", "false_detections_per_collage")} for k, v in res["by_k"].items()}}, indent=1))

    if a.examples:  # qualitative: real multi-person photos found in the raw dataset (no ground truth)
        found = []
        for cname in CLASS_NAMES:
            for p in sorted((RAW_DIR / cname).iterdir()):
                try: im = read_image_file(p)
                except Exception: continue
                if im.shape[1] < 800: continue
                im = limit_side(im, 960); out = analyze_image(bundle, det, im, 0.5, a.margin)
                if out["summary"]["total"] >= 3: found.append((out["summary"]["total"], cname, p.name, im, out))
        found.sort(key=lambda r: -r[0]); info = []
        for i, (n, cname, name, im, out) in enumerate(found[:2]):
            cv2.imwrite(str(RESULTS_DIR / "samples" / f"real_photo_example_{i+1}.png"), draw(im, out["faces"]))
            info.append({"file": f"dataset/raw/{cname}/{name}", "faces_found": n, "summary": out["summary"]})
        (RESULTS_DIR / "evaluation" / "real_photo_examples.json").write_text(json.dumps({"note": "qualitative only; no ground-truth boxes", "examples": info}, indent=2))
        print("real photo examples:", info, "| candidates with >=3 faces:", len(found))


if __name__ == "__main__":
    main()
