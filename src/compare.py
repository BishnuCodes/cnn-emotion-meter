"""
compare.py - put the three experiments side by side.

    python src/compare.py

Saves results/comparison.md (table) and results/comparison.png (validation curves).
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NAMES = ["A_baseline", "B_regularized", "C_final"]


def main():
    rows, hists = [], {}
    for n in NAMES:
        with open(os.path.join("results", n, "history.json")) as f:
            hj = json.load(f)
        with open(os.path.join("results", n, "test_metrics.json")) as f:
            tm = json.load(f)
        s = hj["summary"]
        hists[n] = hj["history"]
        gap = s["train_accuracy_at_best"] - s["best_val_accuracy"]
        rows.append(f"| {n} | {s['parameters']:,} | {s['best_epoch']}/{s['epochs_run']} | "
                    f"{s['train_accuracy_at_best']:.3f} | {s['best_val_accuracy']:.3f} | {gap:+.3f} | "
                    f"{tm['test_accuracy']:.3f} | {tm['macro_f1']:.3f} | "
                    f"{tm['per_class']['happy']['f1-score']:.2f} / "
                    f"{tm['per_class']['neutral']['f1-score']:.2f} / "
                    f"{tm['per_class']['sad']['f1-score']:.2f} | {s['train_minutes']} |")
    table = ("| Model | Parameters | Best epoch / run | Train acc | Val acc | Train-Val gap | "
             "Test acc | Test macro F1 | F1 happy / neutral / sad | Minutes (CPU) |\n"
             "|---|---|---|---|---|---|---|---|---|---|\n" + "\n".join(rows) + "\n")
    with open(os.path.join("results", "comparison.md"), "w") as f:
        f.write(table)
    print(table)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
    for n in NAMES:
        h = hists[n]
        line, = ax[0].plot(h["val_accuracy"], label=f"{n} validation")
        ax[0].plot(h["accuracy"], "--", color=line.get_color(), alpha=0.5, label=f"{n} train")
        ax[1].plot(h["val_loss"], color=line.get_color(), label=f"{n} validation")
    ax[0].set_title("Accuracy (solid = validation, dashed = train)"); ax[0].set_xlabel("epoch")
    ax[1].set_title("Validation loss"); ax[1].set_xlabel("epoch")
    ax[0].legend(fontsize=7); ax[1].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join("results", "comparison.png"), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
