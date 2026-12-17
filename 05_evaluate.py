"""
STEP 5 - ONE evaluation script for ALL models (small CNNs, ResNet18, MLP, GNN).

Input: one or more predictions files in the common format
    path, true, pred[, confidence]       (pred EMPTY = the model gave no answer)
plus, if present, the "<file>.meta.json" with parameters / size / speed.

The SAME rules for everybody:
  - accuracy       = correct answers / ALL images. An empty pred (e.g. MediaPipe found no hand)
                     counts as WRONG: in the real app the user would get no letter either.
  - coverage       = fraction of images where the model gave an answer (100% for CNNs)
  - macro F1       = F1 computed for each letter, then averaged: every letter weighs the same,
                     even if we have fewer photos of it
  - per-letter accuracy and a confusion matrix (which letters are confused with which:
    we expect pairs like M/N, U/V, A/S/E/T)

How to run it: put the prediction files in PREDICTION_FILES below, then run
    python 05_evaluate.py
Writes in OUT_DIR:
    results_table.csv          one row per model: accuracy, coverage, macro F1, parameters, MB, ms/image
    <model>_per_class.csv      accuracy, precision, recall, F1 for each letter
    <model>_confusion.png      the confusion matrix (rows = true letter, columns = predicted)
"""

import csv
import json
from pathlib import Path

import numpy as np

# ---- SETTINGS: change these, then run the script ----
PREDICTION_FILES = [                       # one or more predictions CSV files (any model)
    "predictions/resnet_v3_test.csv",
     "predictions/tiny_v4_test.csv",
]
OUT_DIR = "results_test"

NO_ANSWER = "(none)"   # column of the confusion matrix for "no answer"


def read_predictions(path):
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    true = [r["true"] for r in rows]
    pred = [r["pred"].strip() or NO_ANSWER for r in rows]
    return true, pred


def evaluate(true, pred):
    classes = sorted(set(true))                       # the letters present in this test set
    cols = classes + sorted(set(pred) - set(classes))  # wrong letters not in the test set + (none)
    ci, cj = {c: i for i, c in enumerate(classes)}, {c: j for j, c in enumerate(cols)}
    cm = np.zeros((len(classes), len(cols)), dtype=int)
    for t, p in zip(true, pred):
        cm[ci[t], cj[p]] += 1

    per_class = []
    for c in classes:
        tp = cm[ci[c], cj[c]]
        n_true = cm[ci[c]].sum()                                  # images of letter c
        n_pred = cm[:, cj[c]].sum()                               # times the model said c
        recall = tp / n_true if n_true else 0.0                   # = accuracy on letter c
        precision = tp / n_pred if n_pred else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class.append({"letter": c, "n": int(n_true), "accuracy": round(recall, 4),
                          "precision": round(precision, 4), "f1": round(f1, 4)})

    n = len(true)
    summary = {
        "n_images": n,
        "accuracy": round(sum(t == p for t, p in zip(true, pred)) / n, 4),
        "coverage": round(sum(p != NO_ANSWER for p in pred) / n, 4),
        "macro_f1": round(float(np.mean([r["f1"] for r in per_class])), 4),
    }
    return summary, per_class, cm, classes, cols


def plot_confusion(cm, rows, cols, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)          # each row as a fraction
    fig, ax = plt.subplots(figsize=(0.32 * len(cols) + 2, 0.32 * len(rows) + 1.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=90, fontsize=7)
    ax.set_yticks(range(len(rows)), rows, fontsize=7)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=9)
    fig.colorbar(im, fraction=0.03)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    out = Path(OUT_DIR)
    out.mkdir(parents=True, exist_ok=True)

    table = []
    for f in PREDICTION_FILES:
        name = Path(f).stem
        true, pred = read_predictions(f)
        summary, per_class, cm, rows, cols = evaluate(true, pred)
        meta_file = Path(str(f) + ".meta.json")
        meta = json.loads(meta_file.read_text()) if meta_file.exists() else {}
        table.append({"predictions": name, **summary,
                      **{k: meta.get(k, "") for k in ["model", "n_params", "file_MB", "ms_per_image"]}})
        with open(out / f"{name}_per_class.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(per_class[0].keys()))
            w.writeheader(); w.writerows(per_class)
        try:
            plot_confusion(cm, rows, cols, f"{name}  acc={summary['accuracy']:.2f}", out / f"{name}_confusion.png")
        except ImportError:
            pass
        worst = sorted(per_class, key=lambda r: r["accuracy"])[:3]
        print(f"{name}: accuracy {summary['accuracy']:.3f}  coverage {summary['coverage']:.3f}  "
              f"macro F1 {summary['macro_f1']:.3f}   hardest letters: "
              + ", ".join(f"{r['letter']} ({r['accuracy']:.2f})" for r in worst))

    with open(out / "results_table.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
        w.writeheader(); w.writerows(table)
    print(f"table saved in {out / 'results_table.csv'}")


if __name__ == "__main__":
    main()
