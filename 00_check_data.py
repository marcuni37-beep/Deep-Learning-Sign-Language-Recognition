"""
STEP 0 - Look at the new dataset (ASL-HG) BEFORE training. Run it once.

Why: our split by person (processing_common.person_split) is based on an ASSUMPTION:
in every letter folder, the photos sorted by number come person by person
(photos 1-100 = person 1, 101-200 = person 2, ...). If this is wrong, the same person
could be in train AND in test, and the test result would be too optimistic (data leakage, Week 11).
We also check that the center square crop of preprocess() does not cut the hand away.

What it does:
  1. Prints how many photos each letter folder has (we expect 1000), with the first and last file name.
  2. Prints the size of a few photos (in pixels).
  3. Saves check_data.png: for ONE letter, the first photo of each "person"
     (positions 0, 100, 200, ..., 900 in the sorted list):
       top row    = the raw photo
       bottom row = what the CNN really sees (preprocess: square crop + 64x64)
     If the 10 columns look like 10 DIFFERENT people/backgrounds, the assumption is probably right.
     Then also look at position 99 and 100 (last photo of person 1, first of person 2) in a file explorer.

How to run it: change DATA_DIR (and LETTER if you want), then run
    python 00_check_data.py
It only READS the dataset.
"""

from pathlib import Path

import matplotlib.pyplot as plt
from PIL import Image, ImageOps

import processing_common as dc

# ---- SETTINGS: change these, then run the script ----
DATA_DIR = r"PATH/TO/ASL-HG/raw"   # ASL-HG folder with the RAW photos, one sub-folder per letter
LETTER = "A"                       # the letter shown in check_data.png
OUT_FILE = "check_data.png"


def main():
    # ---- 1. how many photos per letter ----
    for letter in dc.CLASSES:
        images = dc.list_images(DATA_DIR, letter)          # sorted by the number in the name
        print(f"{letter}: {len(images)} photos   first: {images[0].name}   last: {images[-1].name}")

    # ---- 2. size of a few photos ----
    images = dc.list_images(DATA_DIR, LETTER)
    for p in images[:3]:
        print(f"{p.name}: {Image.open(p).size} pixels (width, height)")

    # ---- 3. first photo of each person: raw and preprocessed ----
    positions = [person * dc.IMAGES_PER_PERSON for person in range(10)]   # 0, 100, ..., 900
    fig, axes = plt.subplots(2, 10, figsize=(20, 4.5))
    for col, pos in enumerate(positions):
        raw = ImageOps.exif_transpose(Image.open(images[pos]))   # as the phone shows it (same as preprocess)
        axes[0, col].imshow(raw)
        axes[0, col].set_title(f"person {dc.person_number(pos)}\n{images[pos].name}", fontsize=8)
        axes[1, col].imshow(dc.preprocess(images[pos]))            # what the CNN sees (64x64)
        axes[0, col].axis("off")
        axes[1, col].axis("off")
    fig.suptitle(f"letter {LETTER}: top = raw photo, bottom = 64x64 input of the CNN")
    fig.tight_layout()
    fig.savefig(OUT_FILE, dpi=100)
    print(f"saved {OUT_FILE}")


if __name__ == "__main__":
    main()
