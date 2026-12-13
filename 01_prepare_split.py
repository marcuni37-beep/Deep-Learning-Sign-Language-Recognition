"""
STEP 1 (only for the MediaPipe models MLP/GNN) - write the train/validation split to a CSV file.

The split itself is made by processing_common.block_split(): the SAME function used by the CNNs, so all
models (CNN, MLP, GNN) use exactly the same train and validation images. How the split works
(block split with a gap, 1 frame every 3, J and Z removed) is explained in processing_common.py.

This script only writes the list to output/splits.csv, which 02_extract_landmarks.py reads.
The CNNs do NOT need it: they call block_split() directly.

How to run it:
    python 01_prepare_split.py --data "PATH/TO/asl_alphabet_train/asl_alphabet_train" --out output

It only READS the dataset. It never changes or moves the original images.
"""

import argparse
import csv
from pathlib import Path

import processing_common as dc


def main():
    parser = argparse.ArgumentParser(description="Step 1: write the block split to splits.csv")
    parser.add_argument("--data", required=True,
                        help="folder that contains one sub-folder per class (A, B, C, ..., del, nothing, space)")
    parser.add_argument("--out", default="output", help="folder where the CSV is written")
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for split in ["train", "val"]:
        paths, labels = dc.block_split(args.data, split)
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
    print(f"classes: {len({r['label'] for r in rows})}   train images: {n_train}   validation images: {n_val}")
    print(f"saved to {out_file}")


if __name__ == "__main__":
    main()
