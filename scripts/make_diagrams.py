"""Draws the architecture diagrams used in the report (matplotlib only)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "documentation" / "figures"; OUT.mkdir(parents=True, exist_ok=True)
INK, TEAL, AMBER, PALE, GREY = "#10242B", "#0F6B5C", "#B4541A", "#E6F3F0", "#EEF2F3"

def box(ax, x, y, w, h, text, fc=GREY, ec=INK, fs=9, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=fc, ec=ec, lw=1.2))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=INK, fontweight="bold" if bold else "normal", wrap=True)

def arrow(ax, x1, y1, x2, y2, label=None, color=INK):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", color=color, lw=1.4))
    if label:
        ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.13, label, ha="center", fontsize=8, color=color)

def canvas(w, h):
    fig, ax = plt.subplots(figsize=(w, h)); ax.set_xlim(0, w); ax.set_ylim(0, h); ax.axis("off"); return fig, ax

# 1. system architecture ------------------------------------------------------
fig, ax = canvas(12, 6.2)
ax.text(0.2, 5.85, "Runtime (what the user demonstrates)", fontsize=11, fontweight="bold", color=INK)
box(ax, 0.2, 3.9, 2.6, 1.5, "Browser\nNext.js 14 + React\nTypeScript, Tailwind,\nshadcn/ui, Lucide", PALE, TEAL, 9, True)
box(ax, 4.2, 3.9, 7.6, 1.5, "", PALE, TEAL)
ax.text(4.35, 5.2, "FastAPI backend (Uvicorn)", fontsize=9.5, fontweight="bold", color=TEAL)
for i, t in enumerate(["routes/\nprediction.py", "preprocessing.py\nOpenCV + NumPy", "model_loader.py\n+ prediction.py", "CNN\n(Keras / TensorFlow)"]):
    box(ax, 4.35 + i * 1.88, 4.0, 1.7, 0.95, t, "white", INK, 8)
    if i: arrow(ax, 4.35 + i * 1.88 - 0.18, 4.47, 4.35 + i * 1.88, 4.47)
arrow(ax, 2.85, 4.95, 4.15, 4.95, "POST /predict-image\n(multipart image)")
arrow(ax, 4.15, 4.2, 2.85, 4.2, "JSON: class, confidence")
box(ax, 8.9, 2.55, 2.9, 0.85, "models/face_mask_detectors.h5\n(loaded once at startup)", "white", AMBER, 8)
arrow(ax, 10.35, 3.4, 10.35, 3.9, color=AMBER)
ax.text(0.2, 2.45, "Offline pipeline (run once to build the model)", fontsize=11, fontweight="bold", color=INK)
steps = ["dataset/raw\n(public dataset)", "prepare_dataset.py\nverify, de-duplicate,\nsplit 70/15/15", "dataset/processed\ntrain / val / test", "train.py\nCNN training", "evaluate.py\ntest-set metrics"]
for i, t in enumerate(steps):
    box(ax, 0.2 + i * 2.35, 0.45, 2.0, 1.25, t, GREY, INK, 8.5)
    if i: arrow(ax, 0.2 + i * 2.35 - 0.33, 1.07, 0.2 + i * 2.35, 1.07)
arrow(ax, 8.25, 1.7, 9.6, 2.55, "saves .h5", AMBER)
fig.tight_layout(); fig.savefig(OUT / "diagram_system_architecture.png", dpi=150); plt.close(fig)

# 2. preprocessing workflow -----------------------------------------------------
fig, ax = canvas(12, 2.6)
steps = [("Image file / upload\n(JPEG, PNG, WebP, BMP)", GREY), ("Decode\ncv2.imdecode\n(BGR, uint8)", GREY), ("Resize 200 x 200\nINTER_AREA", GREY), ("BGR to RGB\ncv2.cvtColor", GREY), ("Scale to [0, 1]\nuint8 / 255.0\n(float32)", GREY), ("Batch (1,200,200,3)\nto the CNN", PALE)]
for i, (t, c) in enumerate(steps):
    box(ax, 0.15 + i * 1.97, 0.7, 1.7, 1.3, t, c, TEAL if c == PALE else INK, 8.5)
    if i: arrow(ax, 0.15 + i * 1.97 - 0.27, 1.35, 0.15 + i * 1.97, 1.35)
ax.text(0.15, 0.25, "The same functions are used by train.py, evaluate.py and the API (backend/app/preprocessing.py).", fontsize=9, color=INK)
fig.tight_layout(); fig.savefig(OUT / "diagram_preprocessing.png", dpi=150); plt.close(fig)

# 3. CNN architecture -----------------------------------------------------------
fig, ax = canvas(12, 3.8)
blocks = [("Input\n200x200x3", GREY), ("Conv 3x3, 16\nBN + ReLU\nMaxPool 2\n100x100x16", PALE), ("Conv 3x3, 32\nBN + ReLU\nMaxPool 2\n50x50x32", PALE), ("Conv 3x3, 64\nBN + ReLU\nMaxPool 2\n25x25x64", PALE),
          ("MaxPool 2\n12x12x64\nFlatten\n9216", GREY), ("Dropout 0.5\nDense 128\nReLU\nDropout 0.3", GREY), ("Dense 1\nSigmoid\nP(without_mask)", "#FBEBDD")]
for i, (t, c) in enumerate(blocks):
    box(ax, 0.15 + i * 1.68, 1.0, 1.45, 2.0, t, c, AMBER if i == 6 else (TEAL if c == PALE else INK), 8.2)
    if i: arrow(ax, 0.15 + i * 1.68 - 0.23, 2.0, 0.15 + i * 1.68, 2.0)
ax.text(0.15, 0.55, "Three convolutional layers (green). Output < 0.5 -> with_mask (class 0); output >= 0.5 -> without_mask (class 1).  1,203,825 parameters.", fontsize=9, color=INK)
fig.tight_layout(); fig.savefig(OUT / "diagram_cnn_architecture.png", dpi=150); plt.close(fig)

# 4. request sequence -----------------------------------------------------------
fig, ax = canvas(12, 4.6)
cols = {"User": 1.2, "Next.js UI": 4.0, "FastAPI": 7.0, "CNN model": 10.2}
for name, x in cols.items():
    box(ax, x - 0.9, 4.0, 1.8, 0.5, name, PALE, TEAL, 9, True); ax.plot([x, x], [0.3, 4.0], color="#9AA7AB", lw=1, ls="--")
msgs = [("User", "Next.js UI", 3.5, "choose image"), ("Next.js UI", "Next.js UI", 3.1, "validate type/size, show preview"), ("Next.js UI", "FastAPI", 2.7, "POST /predict-image"),
        ("FastAPI", "FastAPI", 2.3, "validate, decode, resize, RGB, /255"), ("FastAPI", "CNN model", 1.9, "batch (1,200,200,3)"), ("CNN model", "FastAPI", 1.5, "sigmoid score"),
        ("FastAPI", "Next.js UI", 1.1, "JSON {class, confidence}"), ("Next.js UI", "User", 0.7, "label + confidence %")]
for a, b, y, t in msgs:
    if a == b: ax.text(cols[a] + 0.1, y + 0.06, t, fontsize=8, color=INK); ax.plot([cols[a], cols[a] + 0.07], [y, y], color=INK)
    else: arrow(ax, cols[a], y, cols[b], y, t)
fig.tight_layout(); fig.savefig(OUT / "diagram_sequence.png", dpi=150); plt.close(fig)
print("ok")
