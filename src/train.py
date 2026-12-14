"""
train.py - train one CNN version and save everything needed for the report.

    python src/train.py --model C_final --epochs 40

Saves into results/<model>/ :
    model.keras         best weights (highest validation accuracy)
    history.json        loss / accuracy of every epoch
    training_curves.png
    train_log.txt       printed log
"""
import argparse
import json
import os
import random
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import data
import models


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


def class_weights(y):
    """Happy has ~1.5x more images than sad. Weight = total / (classes * count),
    so mistakes on the smaller classes cost more in the loss."""
    counts = np.bincount(y, minlength=len(data.CLASSES))
    w = len(y) / (len(data.CLASSES) * counts)
    return {i: float(v) for i, v in enumerate(w)}


def save_curves(h, path, title):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(h["accuracy"], label="train")
    ax[0].plot(h["val_accuracy"], label="validation")
    ax[0].set_title(f"{title} - accuracy"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(h["loss"], label="train")
    ax[1].plot(h["val_loss"], label="validation")
    ax[1].set_title(f"{title} - loss"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="C_final", choices=list(models.BUILDERS))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-class-weights", action="store_true")
    args = ap.parse_args()

    set_seed()
    out = os.path.join("results", args.model)
    os.makedirs(out, exist_ok=True)

    (xtr, ytr), (xva, yva), _ = data.load_all()
    print(data.describe("train", ytr)); print(data.describe("validation", yva))

    model = models.build(args.model)
    model.summary()
    model.compile(optimizer=keras.optimizers.Adam(args.lr),
                  loss="sparse_categorical_crossentropy",     # cross-entropy for integer labels
                  metrics=["accuracy"])

    # the baseline is the "plain" CNN: no class weights, no tricks
    use_cw = (args.model != "A_baseline") and not args.no_class_weights
    cw = class_weights(ytr) if use_cw else None
    print("class weights:", cw)

    callbacks = [
        # keep the epoch with the best validation accuracy
        keras.callbacks.ModelCheckpoint(os.path.join(out, "model.keras"),
                                        monitor="val_accuracy", save_best_only=True),
        # halve the learning rate when validation loss stops improving for 3 epochs
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3, verbose=1),
        # stop if validation accuracy has not improved for 8 epochs
        keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=8,
                                      restore_best_weights=True),
    ]

    t0 = time.time()
    hist = model.fit(xtr, ytr, validation_data=(xva, yva), epochs=args.epochs,
                     batch_size=args.batch, class_weight=cw, callbacks=callbacks,
                     shuffle=True, verbose=2)
    minutes = (time.time() - t0) / 60

    h = {k: [float(v) for v in vals] for k, vals in hist.history.items()}
    best = int(np.argmax(h["val_accuracy"]))
    summary = {
        "model": args.model,
        "parameters": int(model.count_params()),
        "epochs_run": len(h["loss"]),
        "best_epoch": best + 1,
        "best_val_accuracy": h["val_accuracy"][best],
        "train_accuracy_at_best": h["accuracy"][best],
        "train_minutes": round(minutes, 1),
        "class_weights": cw,
    }
    with open(os.path.join(out, "history.json"), "w") as f:
        json.dump({"summary": summary, "history": h}, f, indent=1)
    save_curves(h, os.path.join(out, "training_curves.png"), args.model)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
