"""Evaluate models/face_mask_detectors.h5 on the held-out split (default: test).

Uses the SAME preprocessing function as the API (backend.app.preprocessing.preprocess_bgr),
reading the image files from disk, so this also validates the inference path.
Writes metrics JSON, classification report, confusion-matrix PNG and per-image predictions.

    python training/evaluate.py [--split test]
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,  # noqa: E402
                             precision_recall_fscore_support, roc_auc_score)

from common import (CLASS_NAMES, CLASS_TO_INDEX, MODEL_PATH, PROCESSED_DIR, RESULTS_DIR, ROOT,  # noqa: E402
                    preprocess_bgr, read_image_file, read_manifest)
from backend.app.model_loader import load_model  # noqa: E402
from backend.app.prediction import interpret_score  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "validation", "test"])
    ap.add_argument("--batch-size", type=int, default=50)
    args = ap.parse_args()

    bundle = load_model(MODEL_PATH)  # also verifies input/output shapes and sigmoid
    rows = read_manifest(args.split)
    paths = [PROCESSED_DIR / args.split / r["class"] / r["filename"] for r in rows]
    y_true = np.array([CLASS_TO_INDEX[r["class"]] for r in rows])

    scores = []
    for i in range(0, len(paths), args.batch_size):
        batch = np.stack([preprocess_bgr(read_image_file(p)) for p in paths[i:i + args.batch_size]])
        scores.append(bundle.model.predict(batch, verbose=0).ravel())
    scores = np.concatenate(scores)
    y_pred = (scores >= 0.5).astype(int)

    acc = accuracy_score(y_true, y_pred)
    p, r, f, sup = precision_recall_fscore_support(y_true, y_pred, labels=[0, 1], zero_division=0)
    mp, mr, mf, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    auc = roc_auc_score(y_true, scores)
    report_txt = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4)

    out = RESULTS_DIR / "evaluation"; out.mkdir(parents=True, exist_ok=True)
    tag = args.split
    metrics = {
        "split": tag, "n_images": int(len(y_true)), "model": MODEL_PATH.name,
        "accuracy": acc, "roc_auc": auc,
        "per_class": {n: {"precision": p[i], "recall": r[i], "f1": f[i], "support": int(sup[i])} for i, n in enumerate(CLASS_NAMES)},
        "macro_avg": {"precision": mp, "recall": mr, "f1": mf},
        "confusion_matrix": {"labels": list(CLASS_NAMES), "matrix": cm.tolist(), "note": "rows = true class, columns = predicted class"},
        "misclassified": int((y_true != y_pred).sum()),
    }
    (out / f"{tag}_metrics.json").write_text(json.dumps(metrics, indent=2, default=float), encoding="utf-8")
    (out / f"{tag}_classification_report.txt").write_text(report_txt, encoding="utf-8")
    with open(out / f"{tag}_predictions.csv", "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["file", "true", "predicted", "raw_score_P_without_mask", "confidence", "correct"])
        for pth, t, s in zip(paths, y_true, scores):
            name, conf = interpret_score(float(s))
            w.writerow([str(pth.relative_to(ROOT)), CLASS_NAMES[t], name, f"{s:.6f}", f"{conf:.6f}", int(CLASS_NAMES[t] == name)])

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, data, fmt, title in ((axes[0], cm, "d", "Counts"), (axes[1], cm / cm.sum(axis=1, keepdims=True), ".1%", "Row-normalised (recall)")):
        im = ax.imshow(data, cmap="Blues"); ax.set_title(f"Confusion matrix - {title}")
        ax.set_xticks([0, 1], CLASS_NAMES); ax.set_yticks([0, 1], CLASS_NAMES)
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, format(data[i, j], fmt), ha="center", va="center", color="white" if data[i, j] > data.max() / 2 else "black", fontsize=13)
    fig.suptitle(f"{tag} split, n={len(y_true)}"); fig.tight_layout()
    (RESULTS_DIR / "confusion_matrix").mkdir(exist_ok=True)
    fig.savefig(RESULTS_DIR / "confusion_matrix" / f"confusion_matrix_{tag}.png", dpi=130)

    print(report_txt); print("confusion matrix [rows=true, cols=pred]:\n", cm)
    print(f"accuracy {acc:.4f}  ROC-AUC {auc:.4f}  misclassified {metrics['misclassified']}/{len(y_true)}")


if __name__ == "__main__":
    main()
