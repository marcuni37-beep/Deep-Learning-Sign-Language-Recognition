"""
STEP 2 - Extract the 21 hand landmarks with MediaPipe.

MediaPipe is a model ALREADY TRAINED by Google. We do not train it: we only use it as a
"feature extractor". For each photo it returns 21 points of the hand (wrist, knuckles,
finger tips), each with 3 numbers (x, y, z) -> 63 numbers per photo.
These 63 numbers will be the input of OUR models (MLP and GNN), which we train ourselves.

Why images can fail (we measured it on a sample of 50 Kaggle images):
  - colours in the wrong order (BGR instead of RGB): only 8/50 hands found!
  - hand in backlight (dark hand in front of a bright window)
  - fingers cut by the border of the image
So we try up to 3 times, and stop at the first attempt that works (a "cascade"):
  attempt 1: the original image
  attempt 2: the image with an extra border around it (the hand is no longer "cut")
  attempt 3: the image made brighter with a gamma correction (helps with backlight)
On our 50-image sample this went from 40/50 to 47/50 hands found.
We do NOT rotate the image to help MediaPipe: the orientation of the hand is part of
the letter (H and U, or K and P, differ mostly by orientation).

What is saved:
  landmarks.csv            one row per image: path, label, split, found (1/0), attempt (1/2/3 or 0),
                           handedness (Left/Right) and the 63 coordinates x0,y0,z0 ... x20,y20,z20
  detection_per_class.csv  for each letter: how many images, how many hands found, percentage.
                           This table goes in the report: if one letter fails much more often,
                           our models see fewer examples of it -> a possible bias to discuss.

Two ways to run it (change the SETTINGS below, then run "python 02_extract_landmarks.py"):
  a) ASL-HG images (train, val and test people), using the CSV made by step 1:
       SPLITS_CSV = "output/splits.csv",  PHOTOS_DIR = None,  OUT_DIR = "output"
  b) Our own photos (test set), in a folder with one sub-folder per letter (A, B, C, ...):
       SPLITS_CSV = None,  PHOTOS_DIR = r"PATH/TO/our_photos",  OUT_DIR = "output_our_photos"
     The SAME function is used for both, so the preprocessing is identical (very important:
     train and test data must go through exactly the same steps).

Needs:  pip install mediapipe pillow numpy
The MediaPipe model file (hand_landmarker.task, about 8 MB) is downloaded automatically the first time.
"""

import csv
import urllib.request
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions, vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
N_POINTS = 21


# ----------------------------------------------------------------------------------------
# 1. Loading an image
# ----------------------------------------------------------------------------------------
def load_rgb(path):
    """Open an image and return it as a numpy array of shape (height, width, 3), in RGB order.
    - We use PIL instead of OpenCV: PIL reads colours as RGB, OpenCV reads them as BGR,
      which was the main reason why MediaPipe failed.
    - exif_transpose turns phone photos the right way up (phones often save the photo
      sideways and only write "rotate me" in the file's EXIF information)."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    return np.array(img)


# ----------------------------------------------------------------------------------------
# 2. The two "helps" used in the cascade
# ----------------------------------------------------------------------------------------
def add_border(rgb, fraction=0.3):
    """Make the image bigger by repeating its edge pixels all around it
    (30% of the size on each side). A hand cut by the border becomes easier to find."""
    pad = int(rgb.shape[0] * fraction)
    return np.pad(rgb, ((pad, pad), (pad, pad), (0, 0)), mode="edge")


def brighten(rgb, gamma=0.6):
    """Gamma correction: every pixel value v (0..255) becomes 255 * (v/255) ** gamma.
    With gamma < 1, dark pixels become much brighter, bright pixels change little.
    That is what we need for a dark hand in front of a bright window."""
    scaled = rgb.astype(np.float32) / 255.0
    return (255.0 * scaled ** gamma).astype(np.uint8)


# The cascade: (attempt number, name, function that changes the image)
ATTEMPTS = [
    (1, "original", lambda rgb: rgb),
    (2, "border",   add_border),
    (3, "brighter", brighten),
]


# ----------------------------------------------------------------------------------------
# 3. MediaPipe
# ----------------------------------------------------------------------------------------
def make_detector(model_path, confidence=0.5):
    """Create the MediaPipe Hand Landmarker (the new 'Tasks' API; the old mp.solutions.hands
    does not exist any more in recent MediaPipe versions)."""
    options = vision.HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,   # single photos, not a video
        num_hands=1,                             # every image contains one hand
        min_hand_detection_confidence=confidence,
        min_hand_presence_confidence=confidence,
    )
    return vision.HandLandmarker.create_from_options(options)


def detect_hand(detector, rgb):
    """Run the cascade on one image.
    Returns (attempt, handedness, coords) where coords is a (21, 3) array,
    or (0, "", None) if no attempt found a hand."""
    for attempt, _name, transform in ATTEMPTS:
        image = transform(rgb)
        h, w = image.shape[:2]
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(image))
        result = detector.detect(mp_image)
        if result.hand_landmarks:                       # a hand was found
            points = result.hand_landmarks[0]           # list of 21 points
            # MediaPipe gives x as a fraction of the width and y as a fraction of the height.
            # We convert them to pixels, so that x and y use the same unit also for photos
            # that are not square (our phone photos). z uses the same scale as x.
            # The absolute position and size do not matter: they are removed by the
            # normalization in the next step (wrist at 0,0,0 and fixed hand size).
            coords = np.array([[p.x * w, p.y * h, p.z * w] for p in points], dtype=np.float32)
            handedness = result.handedness[0][0].category_name   # "Left" or "Right"
            return attempt, handedness, coords
    return 0, "", None


# ----------------------------------------------------------------------------------------
# 4. Which images to process
# ----------------------------------------------------------------------------------------
def images_from_splits(splits_csv):
    """Read the CSV made by step 1: (path, label, split) for every ASL-HG image."""
    with open(splits_csv, newline="", encoding="utf-8") as f:
        return [(r["path"], r["label"], r["split"]) for r in csv.DictReader(f)]


def images_from_photo_folder(folder):
    """Our own photos: one sub-folder per letter. They are all TEST images."""
    items = []
    for class_folder in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
        for img in sorted(class_folder.iterdir()):
            if img.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                items.append((str(img.resolve()), class_folder.name, "test"))
    return items


# ---- SETTINGS: change these, then run the script. Fill in ONE of SPLITS_CSV / PHOTOS_DIR, the other is None ----
SPLITS_CSV = "output/splits.csv"            # splits.csv made by step 1 (ASL-HG images), or None
PHOTOS_DIR = None                           # folder with our own photos, one sub-folder per letter, or None
OUT_DIR = "output"                          # where to save the results
MEDIAPIPE_MODEL = "hand_landmarker.task"    # MediaPipe model file (downloaded the first time)


def main():
    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Download the MediaPipe model the first time
    model_path = Path(MEDIAPIPE_MODEL)
    if not model_path.exists():
        print("downloading the MediaPipe hand model ...")
        urllib.request.urlretrieve(MODEL_URL, model_path)

    items = images_from_splits(SPLITS_CSV) if SPLITS_CSV else images_from_photo_folder(PHOTOS_DIR)
    print(f"{len(items)} images to process")

    detector = make_detector(model_path)

    # Column names: path, label, split, found, attempt, handedness, x0, y0, z0, ..., x20, y20, z20
    coord_names = [f"{axis}{i}" for i in range(N_POINTS) for axis in ("x", "y", "z")]
    header = ["path", "label", "split", "found", "attempt", "handedness"] + coord_names

    # Counters for the per-class table
    total = defaultdict(int)
    found = defaultdict(int)
    per_attempt = defaultdict(int)

    with open(out_dir / "landmarks.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for k, (path, label, split) in enumerate(items, start=1):
            attempt, handedness, coords = detect_hand(detector, load_rgb(path))
            total[label] += 1
            per_attempt[attempt] += 1
            if coords is not None:
                found[label] += 1
                values = [f"{v:.4f}" for v in coords.flatten()]   # 21x3 -> 63 numbers
            else:
                values = [""] * len(coord_names)                    # empty cells: no hand
            writer.writerow([path, label, split, int(coords is not None), attempt, handedness] + values)
            if k % 500 == 0:
                print(f"  {k}/{len(items)} done")

    # Per-class detection table (goes into the report)
    with open(out_dir / "detection_per_class.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "images", "hands_found", "percent_found"])
        for label in sorted(total):
            pct = 100.0 * found[label] / total[label]
            writer.writerow([label, total[label], found[label], f"{pct:.1f}"])
            print(f"  {label:8s} {found[label]:5d}/{total[label]:5d}  ({pct:.1f}%)")

    n_found = sum(found.values())
    print(f"hands found: {n_found}/{len(items)}")
    print(f"found at attempt 1 (original): {per_attempt[1]}, 2 (border): {per_attempt[2]}, "
          f"3 (brighter): {per_attempt[3]}, never: {per_attempt[0]}")
    print("Note: for the class 'nothing' there is no hand, so 'not found' is the CORRECT result there.")


if __name__ == "__main__":
    main()
