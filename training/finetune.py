"""Fine-tune the baseline CNN on detector-style face crops with strong lighting/quality augmentation (resumable).

Why: evaluation showed that (a) the baseline, trained on whole images, loses accuracy on tight detector crops and
(b) accuracy collapses under dark / bright / colour-cast images. Same architecture; weights start from the baseline.

Training data : dataset/processed/.cache/crops_train.npy (variants: whole image + 3 crop-margin ranges); one variant per
                image is drawn at random every epoch.
Augmentation  : flip, exposure x0.35-1.5, gamma 0.6-1.6, contrast 0.5-1.4, per-channel colour gain, illumination gradient
                (30 %), down/up-scaling (30 %), Gaussian noise.
Model choice  : lowest validation loss on crops_validation.npy (whole + 2 crop margins). The test split is NOT used.

  python training/finetune.py --max-seconds 262     # re-run until it prints DONE
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402

from common import PROCESSED_DIR, RESULTS_DIR, ROOT  # noqa: E402

BASELINE = ROOT / "models" / "face_mask_detectors_v1_baseline.h5"
CANDIDATE = ROOT / "models" / "face_mask_detectors_v2_candidate.h5"
CK = ROOT / "models" / "checkpoints_v2"
H = RESULTS_DIR / "training_history"
STATE, LOG = H / "finetune_state.json", H / "finetune_history.csv"
CACHE = PROCESSED_DIR / ".cache"


def augment(img, y):
    img = tf.image.random_flip_left_right(img)
    img = img * tf.random.uniform([], 0.35, 1.5)
    img = tf.pow(tf.clip_by_value(img, 0.0, 1.0), tf.random.uniform([], 0.6, 1.6))
    img = tf.image.random_contrast(img, 0.5, 1.4)
    img = img * tf.random.uniform([3], 0.8, 1.25)
    w = tf.shape(img)[1]
    start = tf.where(tf.random.uniform([]) < 0.3, tf.random.uniform([], 0.25, 1.0), 1.0)
    ramp = tf.linspace(start, 1.0, w)
    ramp = tf.cond(tf.random.uniform([]) < 0.5, lambda: ramp, lambda: tf.reverse(ramp, [0]))
    img = img * ramp[None, :, None]
    size = tf.random.uniform([], 40, 200, tf.int32)
    img = tf.cond(tf.random.uniform([]) < 0.3,
                  lambda: tf.image.resize(tf.image.resize(img, [size, size]), [200, 200]), lambda: img)
    img = img + tf.random.normal(tf.shape(img), stddev=tf.random.uniform([], 0.0, 0.06))
    return tf.clip_by_value(img, 0.0, 1.0), y


def lr_of(m) -> float:
    return float(keras.ops.convert_to_numpy(m.optimizer.learning_rate))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=8); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-seconds", type=float, default=None); ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args(); t_start = time.time()
    keras.utils.set_random_seed(a.seed); CK.mkdir(parents=True, exist_ok=True)
    if a.fresh:
        for p in (STATE, LOG, CK / "last.keras", CK / "best.keras"): p.unlink(missing_ok=True)

    tr = np.load(CACHE / "crops_train.npy", mmap_mode="r"); ytr = np.load(CACHE / "labels_train.npy")
    va = np.load(CACHE / "crops_validation.npy"); yva = np.load(CACHE / "labels_validation.npy")
    K = va.shape[1]
    xva = va.reshape(-1, 200, 200, 3); yva_all = np.repeat(yva, K)
    val_ds = tf.data.Dataset.from_tensor_slices((xva, yva_all)).map(lambda x, y: (tf.cast(x, tf.float32) / 255.0, y)).batch(64)
    n_pos = float(ytr.sum()); w = {0: len(ytr) / (2 * (len(ytr) - n_pos)), 1: len(ytr) / (2 * n_pos)}

    st = {"epoch": 0, "best_val_loss": float("inf"), "best_epoch": 0, "since_best": 0, "finished": False}
    if STATE.is_file() and (CK / "last.keras").is_file():
        st = json.loads(STATE.read_text()); model = keras.models.load_model(CK / "last.keras")
        print(f"Resuming at epoch {st['epoch']} (best val_loss {st['best_val_loss']:.4f} @ {st['best_epoch']})")
    else:
        model = keras.models.load_model(BASELINE, compile=False)
        model.compile(optimizer=keras.optimizers.Adam(a.lr), loss="binary_crossentropy", metrics=["accuracy"])
        base = model.evaluate(val_ds, verbose=0)
        print(f"Baseline on the fine-tuning validation set (whole + 2 crop margins): loss {base[0]:.4f} acc {base[1]:.4f}")
        st["baseline_val_loss"], st["baseline_val_acc"] = float(base[0]), float(base[1])
    if st["finished"]:
        print("Already finished (use --fresh to redo)."); return

    last_s = 0.0
    while st["epoch"] < a.epochs and not st["finished"]:
        if a.max_seconds and last_s and time.time() - t_start + last_s * 1.15 > a.max_seconds:
            print(f"PAUSED at epoch {st['epoch']}: re-run the same command."); return
        e0 = time.time(); rng = np.random.default_rng(a.seed + st["epoch"])
        v = rng.integers(0, tr.shape[1], len(ytr)); x = np.stack([tr[i, k] for i, k in enumerate(v)])
        ds = tf.data.Dataset.from_tensor_slices((x, ytr)).shuffle(len(x), seed=a.seed + st["epoch"]).map(
            lambda a_, b_: (tf.cast(a_, tf.float32) / 255.0, b_), num_parallel_calls=tf.data.AUTOTUNE).map(augment, num_parallel_calls=tf.data.AUTOTUNE).batch(a.batch_size).prefetch(2)
        h = model.fit(ds, validation_data=val_ds, epochs=1, verbose=0, class_weight=w, shuffle=False).history
        last_s = time.time() - e0; st["epoch"] += 1
        row = {"epoch": st["epoch"], "loss": h["loss"][0], "accuracy": h["accuracy"][0], "val_loss": h["val_loss"][0], "val_accuracy": h["val_accuracy"][0], "lr": lr_of(model), "seconds": round(last_s, 1)}
        new = not LOG.is_file()
        with open(LOG, "a", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(row)); (wr.writeheader() if new else None); wr.writerow(row)
        print(f"epoch {row['epoch']:2d} loss {row['loss']:.4f} acc {row['accuracy']:.4f} | val_loss {row['val_loss']:.4f} val_acc {row['val_accuracy']:.4f} | lr {row['lr']:.1e} | {last_s:.0f}s")
        if row["val_loss"] < st["best_val_loss"] - 1e-4:
            st.update(best_val_loss=row["val_loss"], best_epoch=st["epoch"], since_best=0); model.save(CK / "best.keras")
        else:
            st["since_best"] += 1
            if st["since_best"] % 2 == 0 and row["lr"] > 1e-5: model.optimizer.learning_rate.assign(row["lr"] * 0.5)
        if st["since_best"] >= a.patience:
            print("Early stopping."); st["finished"] = True
        if st["epoch"] >= a.epochs: st["finished"] = True
        model.save(CK / "last.keras"); STATE.write_text(json.dumps(st, indent=2))

    if st["finished"]:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        best = keras.models.load_model(CK / "best.keras"); best.save(CANDIDATE)
        re = keras.models.load_model(CANDIDATE, compile=False)
        probe = xva[:64].astype(np.float32) / 255.0
        diff = float(np.abs(best.predict(probe, verbose=0) - re.predict(probe, verbose=0)).max())
        rows = list(csv.DictReader(open(LOG))); ep = [int(r["epoch"]) for r in rows]
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
        for k, axx, t in (("accuracy", ax[0], "Accuracy"), ("loss", ax[1], "Loss")):
            axx.plot(ep, [float(r[k]) for r in rows], marker="o", label="train (augmented)"); axx.plot(ep, [float(r["val_" + k]) for r in rows], marker="o", label="validation")
            if k == "loss": axx.axhline(st["baseline_val_loss"], color="gray", ls=":", label="baseline (before fine-tuning)")
            else: axx.axhline(st["baseline_val_acc"], color="gray", ls=":", label="baseline (before fine-tuning)")
            axx.axvline(st["best_epoch"], color="gray", ls="--", lw=1, label=f"best epoch ({st['best_epoch']})"); axx.set_xlabel("epoch"); axx.set_title(f"Fine-tuning: {t.lower()}"); axx.grid(alpha=.3); axx.legend()
        fig.tight_layout(); fig.savefig(H / "finetune_curves.png", dpi=130)
        cfg = {"base_model": BASELINE.name, "candidate": CANDIDATE.name, "lr": a.lr, "batch_size": a.batch_size, "max_epochs": a.epochs, "patience": a.patience, "seed": a.seed,
               "epochs_run": st["epoch"], "best_epoch": st["best_epoch"], "best_val_loss": st["best_val_loss"], "baseline_val_loss": st["baseline_val_loss"], "baseline_val_acc": st["baseline_val_acc"],
               "train_images": int(len(ytr)), "validation_samples": int(len(yva_all)), "h5_roundtrip_max_abs_diff": diff,
               "training_seconds_total": round(sum(float(r["seconds"]) for r in rows), 1),
               "versions": {"python": platform.python_version(), "tensorflow": tf.__version__, "keras": keras.__version__}}
        (H / "finetune_config.json").write_text(json.dumps(cfg, indent=2)); print("Saved", CANDIDATE.name, f"(round-trip diff {diff:.1e})\nDONE")


if __name__ == "__main__":
    main()
