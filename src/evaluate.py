"""
evaluate.py - test a trained model ONCE on the untouched FER-2013 test set.

    python src/evaluate.py --model C_final

Saves into results/<model>/ :
    test_report.txt        accuracy + precision / recall / F1 for each class
    confusion_matrix.png   which class gets confused with which
    mistakes.png           examples of faces the model got wrong (error analysis)
    test_metrics.json
"""
import argparse
import json
import os

import numpy as np
from tensorflow import keras
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, f1_score

import data


def save_confusion(cm, path, title):
    fig, ax = plt.subplots(figsize=(5, 4.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), data.CLASSES); ax.set_yticks(range(3), data.CLASSES)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def save_mistakes(x, y_true, probs, path, per_pair=4, seed=0):
    """Show the most confident wrong predictions for each (true -> predicted) pair."""
    y_pred = probs.argmax(1)
    pairs = [(t, p) for t in range(3) for p in range(3) if t != p]
    fig, axes = plt.subplots(len(pairs), per_pair, figsize=(per_pair * 1.9, len(pairs) * 2.1))
    for r, (t, p) in enumerate(pairs):
        idx = np.where((y_true == t) & (y_pred == p))[0]
        idx = idx[np.argsort(-probs[idx, p])][:per_pair]       # most confident mistakes first
        for c in range(per_pair):
            ax = axes[r, c]; ax.axis("off")
            if c < len(idx):
                i = idx[c]
                ax.imshow(x[i, :, :, 0], cmap="gray")
                ax.set_title(f"{probs[i, p]*100:.0f}% {data.CLASSES[p]}", fontsize=8)
        axes[r, 0].text(-0.35, 0.5, f"true {data.CLASSES[t]}\n-> pred {data.CLASSES[p]}",
                        transform=axes[r, 0].transAxes, ha="right", va="center", fontsize=9)
    fig.suptitle("Most confident mistakes on the test set", fontsize=11)
    fig.tight_layout(); fig.savefig(path, dpi=110, bbox_inches="tight"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="C_final")
    args = ap.parse_args()
    out = os.path.join("results", args.model)

    _, _, (xte, yte) = data.load_all()
    model = keras.models.load_model(os.path.join(out, "model.keras"))
    probs = model.predict(xte, batch_size=256, verbose=0)
    y_pred = probs.argmax(1)

    acc = float((y_pred == yte).mean())
    macro_f1 = float(f1_score(yte, y_pred, average="macro"))
    report = classification_report(yte, y_pred, target_names=data.CLASSES, digits=3)
    cm = confusion_matrix(yte, y_pred)

    text = f"{args.model}\nTest accuracy: {acc:.3f}   Macro F1: {macro_f1:.3f}\n\n{report}\n" \
           f"Confusion matrix (rows = true, columns = predicted; order {data.CLASSES}):\n{cm}\n"
    print(text)
    with open(os.path.join(out, "test_report.txt"), "w") as f:
        f.write(text)
    per_class = classification_report(yte, y_pred, target_names=data.CLASSES, output_dict=True)
    with open(os.path.join(out, "test_metrics.json"), "w") as f:
        json.dump({"test_accuracy": acc, "macro_f1": macro_f1,
                   "per_class": {c: per_class[c] for c in data.CLASSES},
                   "confusion_matrix": cm.tolist()}, f, indent=1)
    save_confusion(cm, os.path.join(out, "confusion_matrix.png"), f"{args.model} (test set)")
    save_mistakes(xte, yte, probs, os.path.join(out, "mistakes.png"))


if __name__ == "__main__":
    main()
