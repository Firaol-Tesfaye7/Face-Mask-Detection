"""Train the 3-convolution CNN on dataset/processed and save models/face_mask_detectors.h5.

Resumable: state is saved after every epoch (models/checkpoints/last.keras + state.json).
Re-run the same command to continue. Use --max-seconds to stop cleanly before a time limit.
Use --fresh to discard previous progress.

    python training/train.py                  # train to completion (early stopping)
    python training/train.py --max-seconds 240  # train in time-boxed chunks, re-run until it says DONE
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import shutil
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
import keras  # noqa: E402
from keras import layers  # noqa: E402

from common import CLASS_NAMES, IMG_SIZE, MODEL_PATH, RESULTS_DIR, ROOT, load_split_uint8, normalize  # noqa: E402

CKPT_DIR = ROOT / "models" / "checkpoints"
HIST_DIR = RESULTS_DIR / "training_history"
STATE_PATH = HIST_DIR / "state.json"
LOG_PATH = HIST_DIR / "history.csv"
FIELDS = ["epoch", "loss", "accuracy", "val_loss", "val_accuracy", "lr", "seconds"]


def conv_block(filters: int, idx: int) -> list:
    return [
        layers.Conv2D(filters, 3, padding="same", use_bias=False, name=f"conv{idx}"),
        layers.BatchNormalization(name=f"bn{idx}"),
        layers.Activation("relu", name=f"relu{idx}"),
        layers.MaxPooling2D(2, name=f"pool{idx}"),
    ]


def build_model() -> keras.Model:
    """Three Conv2D blocks (Conv -> BatchNorm -> ReLU -> MaxPool) -> extra MaxPool -> Flatten
    -> Dropout -> Dense(128) -> Dropout -> Dense(1, sigmoid)."""
    return keras.Sequential(
        [
            keras.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
            *conv_block(16, 1),
            *conv_block(32, 2),
            *conv_block(64, 3),
            layers.MaxPooling2D(2, name="pool4"),
            layers.Flatten(name="flatten"),
            layers.Dropout(0.5, name="dropout1"),
            layers.Dense(128, activation="relu", name="dense"),
            layers.Dropout(0.3, name="dropout2"),
            layers.Dense(1, activation="sigmoid", name="output"),
        ],
        name="face_mask_cnn",
    )


def make_dataset(x: np.ndarray, y: np.ndarray, batch: int, training: bool, seed: int) -> tf.data.Dataset:
    ds = tf.data.Dataset.from_tensor_slices((x, y))
    if training:
        ds = ds.shuffle(len(x), seed=seed, reshuffle_each_iteration=True)

    def to_float(img, label):
        return tf.cast(img, tf.float32) / 255.0, label  # same scale as preprocessing.normalize

    def augment(img, label):  # training only; applied on the [0,1] image
        img = tf.image.random_flip_left_right(img)
        img = tf.image.random_brightness(img, 0.15)
        img = tf.image.random_contrast(img, 0.85, 1.15)
        return tf.clip_by_value(img, 0.0, 1.0), label

    ds = ds.map(to_float, num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.map(augment, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch).prefetch(tf.data.AUTOTUNE)


def get_lr(model) -> float:
    return float(keras.ops.convert_to_numpy(model.optimizer.learning_rate))


def read_log() -> list[dict]:
    if not LOG_PATH.is_file():
        return []
    with open(LOG_PATH, newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20, help="maximum number of epochs")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=5, help="early-stopping patience on val_loss")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-seconds", type=float, default=None, help="stop before starting an epoch that would exceed this")
    ap.add_argument("--fresh", action="store_true", help="discard previous progress and start over")
    ap.add_argument("--benchmark", type=int, default=0, help="only time N training steps, then exit")
    args = ap.parse_args()
    t_start = time.time()

    keras.utils.set_random_seed(args.seed)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    HIST_DIR.mkdir(parents=True, exist_ok=True)
    if args.fresh:
        shutil.rmtree(CKPT_DIR, ignore_errors=True); CKPT_DIR.mkdir(parents=True, exist_ok=True)
        for p in (STATE_PATH, LOG_PATH):
            p.unlink(missing_ok=True)

    print("Loading splits ...")
    x_tr, y_tr, _ = load_split_uint8("train")
    x_va, y_va, _ = load_split_uint8("validation")
    print(f"train {x_tr.shape} validation {x_va.shape}  (class 1 = {CLASS_NAMES[1]})")

    n_pos, n_neg = float(y_tr.sum()), float(len(y_tr) - y_tr.sum())
    class_weight = {0: len(y_tr) / (2 * n_neg), 1: len(y_tr) / (2 * n_pos)}
    train_ds = make_dataset(x_tr, y_tr, args.batch_size, True, args.seed)
    val_ds = make_dataset(x_va, y_va, args.batch_size, False, args.seed)

    state = {"epoch": 0, "best_val_loss": float("inf"), "best_epoch": 0, "since_best": 0, "lr": args.lr, "finished": False}
    last = CKPT_DIR / "last.keras"
    if STATE_PATH.is_file() and last.is_file():
        state = json.loads(STATE_PATH.read_text())
        model = keras.models.load_model(last)
        print(f"Resuming from epoch {state['epoch']} (best val_loss {state['best_val_loss']:.4f} @ epoch {state['best_epoch']})")
    else:
        model = build_model()
        model.compile(optimizer=keras.optimizers.Adam(args.lr), loss="binary_crossentropy", metrics=["accuracy"])
    if state["finished"]:
        print("Training already finished. Use --fresh to retrain."); return
    model.summary()

    if args.benchmark:
        t = time.time(); model.fit(train_ds.take(args.benchmark), epochs=1, verbose=0, class_weight=class_weight, shuffle=False)
        per = (time.time() - t) / args.benchmark
        print(f"{per:.2f} s/step -> ~{per * np.ceil(len(x_tr) / args.batch_size):.0f} s/epoch"); return

    last_epoch_seconds = 0.0
    while state["epoch"] < args.epochs and not state["finished"]:
        if args.max_seconds and last_epoch_seconds and (time.time() - t_start) + last_epoch_seconds * 1.15 > args.max_seconds:
            print(f"PAUSED at epoch {state['epoch']}: re-run the same command to continue."); return
        e0 = time.time()
        h = model.fit(train_ds, validation_data=val_ds, epochs=1, verbose=0, class_weight=class_weight, shuffle=False).history
        last_epoch_seconds = time.time() - e0
        state["epoch"] += 1
        row = {"epoch": state["epoch"], "loss": h["loss"][0], "accuracy": h["accuracy"][0], "val_loss": h["val_loss"][0],
               "val_accuracy": h["val_accuracy"][0], "lr": get_lr(model),
               "seconds": round(last_epoch_seconds, 1)}
        new_file = not LOG_PATH.is_file()
        with open(LOG_PATH, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            if new_file:
                w.writeheader()
            w.writerow(row)
        print(f"epoch {row['epoch']:2d}  loss {row['loss']:.4f} acc {row['accuracy']:.4f} | val_loss {row['val_loss']:.4f} "
              f"val_acc {row['val_accuracy']:.4f} | lr {row['lr']:.1e} | {last_epoch_seconds:.0f}s")

        if row["val_loss"] < state["best_val_loss"] - 1e-4:
            state.update(best_val_loss=row["val_loss"], best_epoch=state["epoch"], since_best=0)
            model.save(CKPT_DIR / "best.keras")
        else:
            state["since_best"] += 1
            if state["since_best"] % 2 == 0 and row["lr"] > 1e-5:  # reduce LR on plateau
                model.optimizer.learning_rate.assign(row["lr"] * 0.5)
        if state["since_best"] >= args.patience:
            print(f"Early stopping: no val_loss improvement for {args.patience} epochs."); state["finished"] = True
        if state["epoch"] >= args.epochs:
            state["finished"] = True
        state["lr"] = get_lr(model)
        model.save(last)
        STATE_PATH.write_text(json.dumps(state, indent=2))

    if state["finished"]:
        finalize(args, state, len(x_tr), len(x_va), class_weight)


def finalize(args, state, n_train, n_val, class_weight) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    best = keras.models.load_model(CKPT_DIR / "best.keras")  # weights of the best val_loss epoch
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    best.save(MODEL_PATH)  # legacy HDF5 format because of the .h5 extension

    # round-trip check: reloaded .h5 must reproduce the in-memory predictions
    reloaded = keras.models.load_model(MODEL_PATH, compile=False)
    probe, _, _ = load_split_uint8("validation")
    probe = normalize(probe[:32])
    max_diff = float(np.abs(best.predict(probe, verbose=0) - reloaded.predict(probe, verbose=0)).max())
    print(f"Saved {MODEL_PATH}  (round-trip max |diff| = {max_diff:.2e})")

    rows = read_log()
    ep = [int(r["epoch"]) for r in rows]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for k, a, t in (("accuracy", ax[0], "Accuracy"), ("loss", ax[1], "Loss")):
        a.plot(ep, [float(r[k]) for r in rows], marker="o", label="train")
        a.plot(ep, [float(r["val_" + k]) for r in rows], marker="o", label="validation")
        a.axvline(state["best_epoch"], color="gray", ls="--", lw=1, label=f"best epoch ({state['best_epoch']})")
        a.set_xlabel("epoch"); a.set_ylabel(t); a.set_title(f"Training and validation {t.lower()}"); a.grid(alpha=.3); a.legend()
    fig.tight_layout(); fig.savefig(HIST_DIR / "training_curves.png", dpi=130)

    buf = []
    best.summary(print_fn=lambda s: buf.append(s))
    (RESULTS_DIR / "evaluation").mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "evaluation" / "model_summary.txt").write_text("\n".join(buf), encoding="utf-8")
    cfg = {
        "architecture": "Sequential: 3x[Conv2D(3x3, same) + BatchNorm + ReLU + MaxPool(2)] -> MaxPool(2) -> Flatten -> Dropout(0.5) -> Dense(128, ReLU) -> Dropout(0.3) -> Dense(1, sigmoid)",
        "conv_filters": [16, 32, 64], "input_shape": [IMG_SIZE, IMG_SIZE, 3], "class_index": {n: i for i, n in enumerate(CLASS_NAMES)},
        "loss": "binary_crossentropy", "optimizer": "Adam", "initial_lr": args.lr, "batch_size": args.batch_size,
        "max_epochs": args.epochs, "early_stopping_patience": args.patience, "lr_reduction": "x0.5 every 2 epochs without val_loss improvement",
        "augmentation": "random horizontal flip, brightness +-0.15, contrast 0.85-1.15 (training only)",
        "class_weight": {str(k): round(v, 4) for k, v in class_weight.items()}, "seed": args.seed,
        "epochs_run": state["epoch"], "best_epoch": state["best_epoch"], "best_val_loss": state["best_val_loss"],
        "train_images": n_train, "validation_images": n_val, "parameters": int(best.count_params()),
        "h5_roundtrip_max_abs_diff": max_diff,
        "versions": {"python": platform.python_version(), "tensorflow": tf.__version__, "keras": keras.__version__, "numpy": np.__version__},
        "training_seconds_total": round(sum(float(r["seconds"]) for r in rows), 1),
    }
    (HIST_DIR / "training_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print("DONE. Next: python training/evaluate.py")


if __name__ == "__main__":
    main()
