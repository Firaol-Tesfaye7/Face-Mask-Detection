"""Figures for the 100% report, drawn from the saved result files in results/evaluation (no numbers typed by hand)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]; EV = ROOT / "results" / "evaluation"; OUT = ROOT / "documentation" / "figures"
INK, TEAL, AMBER, PALE, GREY = "#10242B", "#0F6B5C", "#B4541A", "#E6F3F0", "#EEF2F3"
J = lambda n: json.load(open(EV / n))

def box(ax, x, y, w, h, text, fc=GREY, ec=INK, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal")
def arrow(ax, x1, y1, x2, y2, label=None, color=INK, dy=0.13):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4))
    if label: ax.text((x1 + x2) / 2, (y1 + y2) / 2 + dy, label, ha="center", fontsize=8, color=color)
def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); return fig, ax

# 1. 100% architecture ---------------------------------------------------------
fig, ax = canvas(12, 5.6)
box(ax, 0.2, 3.3, 2.7, 1.9, "Browser: Next.js 14\n\nPhoto tab (upload)\nLive webcam tab\n(getUserMedia, frames\nat up to 8 per second)", PALE, TEAL, 9, True)
box(ax, 4.0, 0.5, 7.8, 4.7, "", PALE, TEAL); ax.text(4.15, 4.95, "FastAPI backend (Uvicorn), models loaded once at start-up", fontsize=9.5, fontweight="bold", color=TEAL)
steps = ["decode image\n(OpenCV)", "face detector\nResNet-10 SSD\n(cv2.dnn)", "crop each face\n+ 40% margin", "preprocess\n200x200 RGB /255", "CNN, all faces\nin one batch\n(compiled)"]
for i, t in enumerate(steps):
    box(ax, 4.15 + i * 1.5, 3.2, 1.35, 1.35, t, "white", INK, 7.6)
    if i: arrow(ax, 4.15 + i * 1.5 - 0.15, 3.87, 4.15 + i * 1.5, 3.87)
box(ax, 4.15, 1.9, 3.5, 0.85, "POST /detect-faces\n(photos and webcam frames)", "white", TEAL, 8.5)
box(ax, 8.1, 1.9, 3.5, 0.85, "POST /predict-image\n(whole image, milestone-1 mode)", "white", INK, 8.5)
box(ax, 4.15, 0.7, 7.45, 0.8, "GET /health: model loaded, face detector loaded, class mapping", "white", INK, 8.5)
arrow(ax, 2.95, 4.5, 4.0, 4.5, "image / frame"); arrow(ax, 4.0, 3.6, 2.95, 3.6, "boxes + labels + counts (JSON)", dy=-0.28)
box(ax, 0.2, 0.5, 3.4, 1.9, "models/\nface_mask_detectors.h5 (CNN)\nface_detector/ (SSD files)", "white", AMBER, 8.5)
arrow(ax, 3.65, 1.45, 4.1, 2.2, color=AMBER)
fig.tight_layout(); fig.savefig(OUT / "diagram100_architecture.png", dpi=150); plt.close(fig)

# 2. webcam loop -------------------------------------------------------------------
fig, ax = canvas(12, 2.9)
st = [("Camera frame\n(video element)", GREY), ("Draw to canvas\nmax 640 px wide,\nJPEG quality 0.7", GREY), ("POST /detect-faces\n(only if the previous\nrequest has finished)", PALE), ("Boxes, labels,\ncounts, latency", PALE), ("Wait for the\nrest of the frame\ninterval, then repeat", GREY)]
for i, (t, c) in enumerate(st):
    box(ax, 0.15 + i * 2.35, 0.8, 2.05, 1.5, t, c, TEAL if c == PALE else INK, 8.5)
    if i: arrow(ax, 0.15 + i * 2.35 - 0.3, 1.55, 0.15 + i * 2.35, 1.55)
ax.text(0.15, 0.3, "Safeguards: at most one request in flight, requests cancelled on stop, paused when the tab is hidden, stops after 5 failures in a row.", fontsize=9, color=INK)
fig.tight_layout(); fig.savefig(OUT / "diagram100_webcam_loop.png", dpi=150); plt.close(fig)

# 3. robustness comparison ----------------------------------------------------------
v1, v2 = J("robustness.json")["conditions"], J("robustness_v2.json")["conditions"]; names = list(v1)
fig, axes = plt.subplots(2, 1, figsize=(11, 7.4))
for ax, key, title in ((axes[0], lambda c: c["whole_image_accuracy"], "Whole-image classification (milestone-1 mode)"), (axes[1], lambda c: c["pipeline"]["end_to_end_accuracy"], "Detector pipeline, end to end (a missed face counts as an error)")):
    x = np.arange(len(names)); w = 0.38
    ax.bar(x - w / 2, [100 * key(v1[n]) for n in names], w, label="baseline (50% model)", color="#9AA7AB"); ax.bar(x + w / 2, [100 * key(v2[n]) for n in names], w, label="final model (fine-tuned)", color=TEAL)
    ax.set_xticks(x, [n.replace("_", "\n", 1) for n in names], fontsize=7.5); ax.set_ylim(0, 100); ax.set_ylabel("accuracy (%)"); ax.set_title(title, fontsize=10); ax.grid(axis="y", alpha=.3); ax.legend(fontsize=8, loc="lower left")
fig.suptitle("Robustness on 600 test images under simulated lighting and image-quality changes", fontsize=11); fig.tight_layout(); fig.savefig(OUT / "chart_robustness.png", dpi=140); plt.close(fig)

# 4. margin analysis (validation) -----------------------------------------------------
a1, a2 = J("detection_validation.json"), J("detection_validation_v2.json"); ms = [float(m) for m in a1["margin_results"]]
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.plot(ms, [100 * a1["margin_results"][str(m)]["accuracy_on_detected"] for m in ms], marker="o", color="#9AA7AB", label="baseline (50% model)")
ax.plot(ms, [100 * a2["margin_results"][str(m)]["accuracy_on_detected"] for m in ms], marker="o", color=TEAL, label="final model (fine-tuned)")
ax.axhline(100 * a1["whole_image_accuracy_on_same_subset"], color="gray", ls=":", label="baseline, whole image (same images)")
ax.axvline(0.4, color=AMBER, ls="--", lw=1, label="margin used (0.4)"); ax.set_xlabel("margin added around the detected face (fraction of face size)"); ax.set_ylabel("validation accuracy (%)")
ax.set_title("Validation accuracy on detected faces versus crop margin", fontsize=10); ax.grid(alpha=.3); ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "chart_margin.png", dpi=140); plt.close(fig)

# 5. detector comparison ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 3.8)); cl = ["with_mask", "without_mask"]; x = np.arange(2); w = 0.36
ax.bar(x - w / 2, [100 * a1["haar"]["per_class_detection_rate"][c] for c in cl], w, label="Haar cascade (classic)", color="#9AA7AB")
ax.bar(x + w / 2, [100 * a1["dnn"]["per_class_detection_rate"][c] for c in cl], w, label="ResNet-10 SSD (used)", color=TEAL)
for i, c in enumerate(cl):
    ax.text(i - w / 2, 100 * a1["haar"]["per_class_detection_rate"][c] + 1.5, f"{100 * a1['haar']['per_class_detection_rate'][c]:.1f}%", ha="center", fontsize=8)
    ax.text(i + w / 2, 100 * a1["dnn"]["per_class_detection_rate"][c] + 1.5, f"{100 * a1['dnn']['per_class_detection_rate'][c]:.1f}%", ha="center", fontsize=8)
ax.set_xticks(x, ["faces with mask", "faces without mask"]); ax.set_ylim(0, 112); ax.set_ylabel("images with a face found (%)"); ax.set_title("Face detector comparison, 600 validation images", fontsize=10); ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="y", alpha=.3)
fig.tight_layout(); fig.savefig(OUT / "chart_detectors.png", dpi=140); plt.close(fig)
print("ok")
