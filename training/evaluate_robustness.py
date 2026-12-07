"""Robustness / lighting evaluation on the TEST split with synthetic image perturbations.

For every condition the 600 test images (limited to 640 px) are perturbed and then evaluated in two ways:
  whole    : the 50%-milestone mode, the whole image goes to the CNN
  pipeline : face detector -> crop with the validation-tuned margin -> CNN (the 100% mode, top face only)

The conditions are SIMULATIONS applied to dataset photos (darkening, gradients, noise, ...). They are not a
substitute for photographs actually taken under those conditions.

  python training/evaluate_robustness.py [--model M.h5 --tag _v2] [--conditions dark,bright]
Results are merged into results/evaluation/robustness<tag>.json so the run can be split over several commands.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

from common import RESULTS_DIR, iter_split_images, preprocess_bgr  # noqa: E402
from backend.app.face_detection import FaceDetector  # noqa: E402
from backend.app.model_loader import load_model  # noqa: E402
from backend.app.pipeline import crop_with_margin  # noqa: E402
from backend.app.prediction import score_batch  # noqa: E402

OUT = RESULTS_DIR / "evaluation"


def _scale(img, f): return np.clip(img.astype(np.float32) * f, 0, 255).astype(np.uint8)


def _contrast(img, f):
    m = img.mean(); return np.clip((img.astype(np.float32) - m) * f + m, 0, 255).astype(np.uint8)


def _backlit(img):
    w = img.shape[1]; g = np.linspace(0.2, 1.0, w, dtype=np.float32)[None, :, None]
    return np.clip(img.astype(np.float32) * g, 0, 255).astype(np.uint8)


def _cast(img):
    o = img.astype(np.float32); o[..., 2] *= 1.3; o[..., 0] *= 0.7; return np.clip(o, 0, 255).astype(np.uint8)


def _noise(img, i):
    rng = np.random.default_rng(1000 + i); return np.clip(img.astype(np.float32) + rng.normal(0, 20, img.shape), 0, 255).astype(np.uint8)


def _jpeg(img, q=15):
    return cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])[1], cv2.IMREAD_COLOR)


def _lowres(img, side=40):
    h, w = img.shape[:2]; k = side / max(h, w)
    small = cv2.resize(img, (max(2, round(w * k)), max(2, round(h * k))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def _rotate(img, i):
    h, w = img.shape[:2]; ang = 15 if i % 2 == 0 else -15
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    return cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)


CONDITIONS = {
    "original": lambda im, i: im,
    "dark_x0.4": lambda im, i: _scale(im, 0.4),
    "very_dark_x0.2": lambda im, i: _scale(im, 0.2),
    "bright_x1.8": lambda im, i: _scale(im, 1.8),
    "low_contrast": lambda im, i: _contrast(im, 0.4),
    "backlit_gradient": lambda im, i: _backlit(im),
    "colour_cast_warm": lambda im, i: _cast(im),
    "blur_sigma3": lambda im, i: cv2.GaussianBlur(im, (0, 0), 3),
    "noise_sigma20": _noise,
    "jpeg_quality15": lambda im, i: _jpeg(im),
    "low_resolution_40px": lambda im, i: _lowres(im),
    "rotation_pm15deg": _rotate,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None); ap.add_argument("--tag", default="")
    ap.add_argument("--conditions", default=",".join(CONDITIONS)); ap.add_argument("--margin", type=float, default=None)
    a = ap.parse_args()
    bundle = load_model(a.model) if a.model else load_model(); det = FaceDetector()
    vfile = OUT / f"detection_validation{a.tag}.json"
    margin = a.margin if a.margin is not None else json.loads(vfile.read_text())["chosen_margin"]
    path = OUT / f"robustness{a.tag}.json"
    res = json.loads(path.read_text()) if path.is_file() else {"model": a.model or "models/face_mask_detectors.h5", "margin": margin, "images": 600, "conditions": {}}
    t0 = time.time()
    data = [(y, im) for _, y, im in iter_split_images("test")]
    print(f"loaded {len(data)} images in {time.time()-t0:.0f}s; margin {margin}")
    for name in a.conditions.split(","):
        t = time.time(); y_all, whole_ok, det_n, pipe_ok = [], 0, 0, 0
        X = []
        pert = [(y, CONDITIONS[name](im, i)) for i, (y, im) in enumerate(data)]
        batch = np.stack([preprocess_bgr(im) for _, im in pert])
        whole_pred = np.concatenate([(score_batch(bundle, batch[k:k + 64]) >= 0.5) for k in range(0, len(batch), 64)]).astype(int)
        whole_ok = int(sum(int(p == y) for p, (y, _) in zip(whole_pred, pert)))
        for (y, im) in pert:
            boxes = det.detect(im)
            if not boxes: continue
            det_n += 1
            s = score_batch(bundle, preprocess_bgr(crop_with_margin(im, boxes[0], margin))[None])[0]
            pipe_ok += int((s >= 0.5) == bool(y))
        n = len(pert)
        res["conditions"][name] = {"whole_image_accuracy": round(whole_ok / n, 4),
                                    "pipeline": {"detection_rate": round(det_n / n, 4), "accuracy_on_detected": round(pipe_ok / max(det_n, 1), 4),
                                                 "end_to_end_accuracy": round(pipe_ok / n, 4)}}
        c = res["conditions"][name]
        print(f"{name:22s} whole {c['whole_image_accuracy']:.4f} | pipeline: det {c['pipeline']['detection_rate']:.3f} acc|det {c['pipeline']['accuracy_on_detected']:.4f} e2e {c['pipeline']['end_to_end_accuracy']:.4f}  ({time.time()-t:.0f}s)")
        path.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
