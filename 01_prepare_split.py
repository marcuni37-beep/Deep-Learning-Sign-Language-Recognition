"""
STEP 1 (only for the MediaPipe models MLP/GNN) - write the train/validation/test split to a CSV file.

The split itself is made by processing_common.person_split(): the SAME function used by the CNNs, so all
models (CNN, MLP, GNN) use exactly the same train, validation and test images. How the split works
(split by PERSON: persons 1-6 train, 7-8 validation, 9-10 test; 24 static letters) is explained in processing_common.py.

This script only writes the list to output/splits.csv, which 02_extract_landmarks.py reads.
The CNNs do NOT need it: they call person_split() directly.

How to run it: change DATA_DIR below, then run
    python 01_prepare_split.py

It only READS the dataset. It never changes or moves the original images.
"""

import csv
from pathlib import Path

import processing_common as dc

# ---- SETTINGS: change these, then run the script ----
DATA_DIR = r"PATH/TO/ASL-HG/raw"   # ASL-HG folder with the RAW photos, one sub-folder per class (A, B, ..., Z, 0, ..., 9)
OUT_DIR = "output"                                           # folder where splits.csv is written


def main():
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for split in ["train", "val", "test"]:           # NEW: also the test people (9 and 10)
        paths, labels = dc.person_split(DATA_DIR, split)
        for path, label in zip(paths, labels):
            rows.append({"path": str(Path(path).resolve()), "label": label,
                         "frame": dc.frame_number(Path(path)), "split": split})

    out_file = out_dir / "splits.csv"
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "frame", "split"])
        writer.writeheader()
        writer.writerows(rows)

    n_train = sum(r["split"] == "train" for r in rows)
    n_val = sum(r["split"] == "val" for r in rows)
    n_test = sum(r["split"] == "test" for r in rows)
    print(f"classes: {len({r['label'] for r in rows})}   train images: {n_train}   validation images: {n_val}   test images: {n_test}")
    print(f"saved to {out_file}")


if __name__ == "__main__":
    main()
