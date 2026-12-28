"""
Build our OWN test set from videos: ONE video per setting (kitchen, bedroom, outside...),
in which one person signs ALL 24 letters in alphabetical order, one after the other.
The script finds by itself where each letter is, and saves the sharpest frames of each letter.

HOW TO FILM (important, otherwise the letters cannot be found):
  - letters in this order: A B C D E F G H I K L M N O P Q R S T U V W X Y (no J, no Z)
  - HOLD each letter STILL for about 3 seconds
  - between two letters, MOVE the hand clearly (e.g. a quick shake), for about 1 second
  - phone still (on a stand or held firmly), whole hand always in the picture

HOW IT FINDS THE LETTERS: it measures how much the picture changes from one frame to the
next. While you hold a letter the picture barely changes ("still" part); between letters it
changes a lot. It expects exactly 24 still parts, and gives them the letters in order.
It always saves a check picture (<video>_check.jpg) with one frame for every letter found:
LOOK AT IT, to be sure that every letter got the right label.

If a video does not give exactly 24 still parts, it says so and saves nothing for that video.
Then: change STILL_FACTOR / MIN_HOLD_S, or write the times by hand in MANUAL_TIMES.

Output: OUT_DIR/A/gaia_kitchen_A_001.jpg ... one folder per letter (folder name = true letter),
the format used by our prediction scripts.

NOTE for the report: frames of the same letter in the same video are very similar, so they are
NOT independent photos. Different videos (settings) are what really adds variety.

How to run it: change the SETTINGS, then run
    python extract_frames.py
It only READS the videos.
"""

from pathlib import Path

import cv2       # installed together with mediapipe (opencv)
import numpy as np

# ---- SETTINGS: change these, then run the script ----
VIDEO_DIR = "/Users/emmaborchini/Downloads/asl_video"
OUT_DIR = "/Users/emmaborchini/Downloads/asl_frames"
PERSON = "emma"
FRAMES_PER_LETTER = 10             # frames saved for every letter in every video
MIN_HOLD_S = 2.0                   # a still part shorter than this (seconds) is not a letter
STILL_FACTOR = 0.3                 # 0..1: higher = more movement still counts as "still"
SKIP = 0.15                        # fraction skipped at the start and end of each letter
MANUAL_TIMES = {                   # only if the automatic search fails for a video:
    # "kitchen.mp4": {"A": (1.0, 3.5), "B": (4.6, 7.2), ...},   # letter: (start s, end s)
}

LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")   # the 24 static letters, in the order they are signed
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def read_motion(video_path):
    """How much the picture changes between consecutive frames (one number per frame)."""
    cap = cv2.VideoCapture(str(video_path))          # phone rotation is applied automatically
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)        # iPhone videos can be saved upside down: rotate them correctly
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    motion, previous = [], None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        motion.append(0.0 if previous is None else float(np.abs(small - previous).mean()))
        previous = small
    cap.release()
    return np.array(motion), fps


def find_letters(motion, fps):
    """Still parts of the video = (first frame, last frame), in time order."""
    window = max(1, int(0.3 * fps))                                   # smooth over 0.3 s
    smooth = np.convolve(motion, np.ones(window) / window, mode="same")
    low, high = np.percentile(smooth, 25), np.percentile(smooth, 95)
    still = smooth < low + STILL_FACTOR * (high - low)
    parts, start = [], None
    for i, s in enumerate(list(still) + [False]):
        if s and start is None:
            start = i
        elif not s and start is not None:
            if i - start >= MIN_HOLD_S * fps:
                parts.append((start, i - 1))
            start = None
    return parts


def sharpness(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()                      # high = sharp, low = blurred


def best_frames(video_path, segments):
    """For every letter segment: the FRAMES_PER_LETTER sharpest frames, one per equal piece."""
    wanted = {}                                                       # frame index -> (letter, piece)
    for letter, (a, b) in segments.items():
        cut = int(SKIP * (b - a + 1))
        a, b = a + cut, b - cut
        n = b - a + 1
        for idx in range(a, b + 1):
            wanted[idx] = (letter, min((idx - a) * FRAMES_PER_LETTER // n, FRAMES_PER_LETTER - 1))
    best = {}                                                         # (letter, piece) -> (sharpness, frame)
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)        # iPhone videos can be saved upside down: rotate them correctly
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx in wanted:
            key, s = wanted[idx], sharpness(frame)
            if key not in best or s > best[key][0]:
                best[key] = (s, frame)
        idx += 1
    cap.release()
    return best


def save_check_picture(path, best):
    """One frame per letter (the middle one), with the letter written on it, in a 6x4 grid."""
    tiles = []
    for letter in LETTERS:
        frames = [f for (l, p), (s, f) in sorted(best.items()) if l == letter]
        tile = np.zeros((240, 240, 3), np.uint8)
        if frames:
            f = frames[len(frames) // 2]
            h, w = f.shape[:2]
            side = min(h, w)
            f = f[(h - side) // 2:(h + side) // 2, (w - side) // 2:(w + side) // 2]
            tile = cv2.resize(f, (240, 240))
        cv2.putText(tile, letter, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 6)
        cv2.putText(tile, letter, (8, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 255, 255), 2)
        tiles.append(tile)
    rows = [np.hstack(tiles[r * 6:(r + 1) * 6]) for r in range(4)]
    cv2.imwrite(str(path), np.vstack(rows))


def main():
    out = Path(OUT_DIR)
    videos = sorted(p for p in Path(VIDEO_DIR).iterdir() if p.suffix.lower() in VIDEO_EXT)
    for video in videos:
        motion, fps = read_motion(video)
        if video.name in MANUAL_TIMES:
            segments = {l: (int(a * fps), int(b * fps)) for l, (a, b) in MANUAL_TIMES[video.name].items()}
            print(f"{video.name}: times written by hand ({len(segments)} letters)")
        else:
            parts = find_letters(motion, fps)
            if len(parts) != len(LETTERS):
                print(f"{video.name}: found {len(parts)} still parts instead of 24 -> SKIPPED")
                print("   still parts (seconds):", ", ".join(f"{a / fps:.1f}-{b / fps:.1f}" for a, b in parts))
                print("   too many: lower STILL_FACTOR or raise MIN_HOLD_S; too few: the opposite;")
                print("   or write the times of this video in MANUAL_TIMES")
                continue
            segments = dict(zip(LETTERS, parts))
            print(f"{video.name}: 24 letters found")

        best = best_frames(video, segments)
        setting = video.stem                                          # "kitchen.mp4" -> "kitchen"
        for (letter, piece), (s, frame) in sorted(best.items()):
            folder = out / letter
            folder.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(folder / f"{PERSON}_{setting}_{letter}_{piece + 1:03d}.jpg"), frame)
        check = out / f"{PERSON}_{setting}_check.jpg"
        save_check_picture(check, best)
        print(f"   saved {len(best)} frames; CHECK the letters in {check}")
    print(f"done: {out.resolve()}")


if __name__ == "__main__":
    main()
