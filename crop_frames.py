"""
Second step after extract_frames.py: crop the hand in every frame, as in the processed images of ASL-HG,
so our CNNs see the same kind of image they were trained on.
MediaPipe finds the 21 points of the hand -> we cut the image around them, with a small margin (the same as Gradio_cnn.py).

How to run it:   python crop_frames.py
It only READS the frames: the cropped images are saved in a new folder.
"""
import os

import mediapipe as mp
import numpy as np
from PIL import Image, ImageOps

# ---- SETTINGS ----
FRAMES_DIR = "/Users/emmaborchini/Downloads/asl_frames"
OUT_DIR = "/Users/emmaborchini/Downloads/asl_frames_cropped"
MARGIN = 0.12        # space around the hand (20 pixels on a 300x300 photo in the processed images)

CLASSES = list("ABCDEFGHIKLMNOPQRSTUVWXY")

hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.3)

saved, not_found = 0, []
for letter in CLASSES:
    letter_dir = os.path.join(FRAMES_DIR, letter)
    if not os.path.exists(letter_dir):
        print(f"letter {letter}: no frames")
        continue
    for file in sorted(os.listdir(letter_dir)):
        if not file.endswith(".jpg"):              # skip the hidden files of the Mac
            continue
        image = Image.open(os.path.join(letter_dir, file)).convert("RGB")

        # 1. find the 21 points of the hand
        result = hands.process(np.array(image))
        if not result.multi_hand_landmarks:        # hand too small in the picture: try again with only the central square
            side = min(image.size)
            image = ImageOps.fit(image, (side, side))
            result = hands.process(np.array(image))
        if not result.multi_hand_landmarks:
            not_found.append(file)
            continue
        x = np.array([p.x for p in result.multi_hand_landmarks[0].landmark]) * image.width
        y = np.array([p.y for p in result.multi_hand_landmarks[0].landmark]) * image.height

        # 2. crop the hand around the points, with a small margin
        margin = MARGIN * max(x.max() - x.min(), y.max() - y.min())
        left, right = max(0, int(x.min() - margin)), min(image.width, int(x.max() + margin))
        top, bottom = max(0, int(y.min() - margin)), min(image.height, int(y.max() + margin))
        if right <= left or bottom <= top:         # hand outside the picture
            not_found.append(file)
            continue

        # 3. save it in the folder of its letter
        os.makedirs(os.path.join(OUT_DIR, letter), exist_ok=True)
        image.crop((left, top, right, bottom)).save(os.path.join(OUT_DIR, letter, file), quality=95)
        saved += 1

print(f"saved {saved} cropped hands in {OUT_DIR}")
print(f"hand not found in {len(not_found)} frames: {not_found}")
