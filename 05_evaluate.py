"""
STEP 5 - ONE evaluation script for ALL the models (small CNNs, ResNet18, MLP, GNN).

It reads the predictions files written by the models (path, true, pred) and, for each model:
    - accuracy: correct answers / ALL the photos. An empty pred (no answer, e.g. MediaPipe found no hand)
      counts as WRONG: in the real app the user would get no letter either.
    - coverage: fraction of photos where the model gave an answer (100% for the CNNs)
    - macro F1: F1 of each letter, then the average (every letter weighs the same)
    - precision, recall and F1 of each letter (classification report)
    - confusion matrix: which letters are confused with which (we expect M/N, U/V, A/S/E/T)
    - some photos where the prediction is wrong (as asked in the Week 3 exercise)
At the end, one table with all the models: accuracy, coverage, macro F1.

How to run it: write the predictions files in the list below and run
    python 05_evaluate.py
"""

import os
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, classification_report, ConfusionMatrixDisplay


# ---------------- Settings ----------------
prediction_files = [                       # the predictions of the models we want to compare
    "predictions/small_ourphotos.csv",
    "predictions/resnet18_ourphotos.csv",
]
os.makedirs("results", exist_ok=True)      # folder for the figures and the table

results_table = []      # one row for each model


for file in prediction_files:
    name = os.path.basename(file).replace(".csv", "")      # e.g. "small_ourphotos"
    print(f"\n================ {name} ================")

    # ---- read the predictions ----
    predictions = pd.read_csv(file, keep_default_na=False)   # keep_default_na=False: an empty pred stays "" (no answer)
    true = predictions["true"]
    pred = predictions["pred"].replace("", "none")         # no answer -> "none" (always wrong)
    letters = sorted(true.unique())                         # the letters in our photos

    # ---- metrics (scikit-learn) ----
    accuracy = accuracy_score(true, pred)
    print(f"Accuracy: {100 * accuracy:.1f}%   Coverage: {100 * coverage:.1f}%   Macro F1: {macro_f1:.3f}")

    # precision, recall and F1 of each letter
    print(classification_report(true, pred, labels=letters, zero_division=0))

    # ---- confusion matrix (rows = true letter, columns = predicted letter) ----
    fig, ax = plt.subplots(figsize=(10, 10))
    ConfusionMatrixDisplay.from_predictions(true, pred, ax=ax, colorbar=False)
    plt.savefig(f"results/{name}_confusion.png")

    # ---- some photos where the prediction is wrong  ----
    wrong = predictions[true != pred]
    if len(wrong) > 0:
        n = min(6, len(wrong))                 # at most 6 photos
        fig, axes = plt.subplots(1, n, figsize=(12, 3))
        if n == 1:
            axes = [axes]                      # with only 1 photo, axes is not a list
        for i in range(n):
            row = wrong.iloc[i]                # the i-th wrong photo
            axes[i].imshow(Image.open(row["path"]))
            axes[i].set_title(f"True: {row['true']}\nPredicted: {row['pred'] or 'none'}")
            axes[i].axis('off')
        plt.tight_layout()
        plt.savefig(f"results/{name}_wrong.png")
        plt.show()

    # ---- one row of the final table ----
    results_table.append({
        "model": name,
        "accuracy": round(accuracy, 3),
        "coverage": round(coverage, 3),
        "macro_F1": round(macro_f1, 3),
    })


# ---------------- Table with all the models ----------------
results_table = pd.DataFrame(results_table)
print("\n", results_table)
results_table.to_csv("results/results_table.csv", index=False)
print("Table saved in results/results_table.csv")