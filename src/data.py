"""
data.py - load the FER-2013 face images for the 3 classes we use.

FER-2013 layout (Kaggle version):
    fer2013/train/<class>/*.png   28,709 training images, 7 emotions
    fer2013/test/<class>/*.png     7,178 test images, 7 emotions
Every image is a 48x48 grayscale face.

We only use 3 classes: happy, neutral, sad.
The official "train" folder is split into our own TRAIN (85%) and VALIDATION (15%) sets.
The official "test" folder is kept untouched and only used once, at the very end.
"""
import os

import cv2
import numpy as np

CLASSES = ["happy", "neutral", "sad"]
IMG = 48


def load_folder(folder):
    """Read every image of the 3 classes into numpy arrays.
    Returns x: (N, 48, 48, 1) uint8 pixels 0..255, y: (N,) int labels 0/1/2."""
    xs, ys = [], []
    for label, name in enumerate(CLASSES):
        class_dir = os.path.join(folder, name)
        for fname in sorted(os.listdir(class_dir)):
            img = cv2.imread(os.path.join(class_dir, fname), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            if img.shape != (IMG, IMG):
                img = cv2.resize(img, (IMG, IMG))
            xs.append(img)
            ys.append(label)
    x = np.stack(xs)[..., np.newaxis]          # add the channel axis -> (N, 48, 48, 1)
    y = np.array(ys, dtype=np.int64)
    return x, y


def stratified_split(x, y, val_fraction=0.15, seed=42):
    """Split so that every class keeps the same proportion in train and validation."""
    rng = np.random.default_rng(seed)
    train_idx, val_idx = [], []
    for c in range(len(CLASSES)):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_fraction))
        val_idx.extend(idx[:n_val])
        train_idx.extend(idx[n_val:])
    train_idx = rng.permutation(train_idx)
    val_idx = np.array(val_idx)
    return (x[train_idx], y[train_idx]), (x[val_idx], y[val_idx])


def load_all(data_dir="fer2013", cache="fer2013_3class.npz"):
    """Returns (x_train, y_train), (x_val, y_val), (x_test, y_test).
    The first call reads ~21,000 PNG files and saves a .npz cache to make later runs fast."""
    if cache and os.path.exists(cache):
        d = np.load(cache)
        return (d["xtr"], d["ytr"]), (d["xva"], d["yva"]), (d["xte"], d["yte"])
    x, y = load_folder(os.path.join(data_dir, "train"))
    (xtr, ytr), (xva, yva) = stratified_split(x, y)
    xte, yte = load_folder(os.path.join(data_dir, "test"))
    if cache:
        np.savez_compressed(cache, xtr=xtr, ytr=ytr, xva=xva, yva=yva, xte=xte, yte=yte)
    return (xtr, ytr), (xva, yva), (xte, yte)


def describe(name, y):
    counts = np.bincount(y, minlength=len(CLASSES))
    parts = ", ".join(f"{c}={n}" for c, n in zip(CLASSES, counts))
    return f"{name:<10} {len(y):>6} images  ({parts})"


if __name__ == "__main__":
    (xtr, ytr), (xva, yva), (xte, yte) = load_all()
    print(describe("train", ytr))
    print(describe("validation", yva))
    print(describe("test", yte))
    print("image array shape:", xtr.shape, xtr.dtype, "pixel range", xtr.min(), "-", xtr.max())
