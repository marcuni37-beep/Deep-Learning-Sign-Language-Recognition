"""
STEP 4 - Use a trained CNN to predict the letters of a set of images, and save the predictions.

It writes a "predictions file" in the COMMON FORMAT that every model of the project uses
(CNNs, MLP, GNN), so that ONE evaluation script (05_evaluate.py) measures all of them the same way:

    predictions CSV:  path, true, pred, confidence
        pred is EMPTY when the model could not answer (for the landmark models: MediaPipe found
        no hand). 05_evaluate.py counts an empty pred as a WRONG answer.
    meta JSON (same name + .meta.json): model name, number of parameters (ALL of them, counted
        with models_cnn.count_parameters), file size in MB, average time per image in ms.

How the time is measured (do the SAME for every model, on the SAME computer):
  - CPU only, 1 thread (the demo runs on a normal laptop; 1 thread makes numbers less noisy)
  - one image at a time (like the demo), after 10 warm-up images that are not counted
  - from the image FILE to the letter: opening + preprocessing + network.
    For MLP/GNN this must include the MediaPipe time too, otherwise the comparison is unfair.

Two ways to run it (change the SETTINGS below, then run "python 04_predict_cnn.py"):
  a) on OUR photos (the real test set: new people, new backgrounds), one sub-folder per letter:
       PHOTOS_DIR = r"PATH/TO/our_photos",  DATA_DIR = None,  OUT_FILE = "predictions/small_ourphotos.csv"
  b) on the validation people of ASL-HG (persons 7-8), as often as you want while choosing hyperparameters:
       PHOTOS_DIR = None,  DATA_DIR = r"PATH/TO/ASL-HG/raw",  SPLIT = "val",   OUT_FILE = "predictions/small_val.csv"
  c) on the test people of ASL-HG (persons 9-10): ONLY ONCE, at the end, with the final chosen models:
       PHOTOS_DIR = None,  DATA_DIR = r"PATH/TO/ASL-HG/raw",  SPLIT = "test",  OUT_FILE = "predictions/small_test.csv"
The preprocessing is the same function used in training (processing_common.preprocess), with the
same normalization (val_transform in processing_common.py).
"""

import csv
import json
import os
import time
from pathlib import Path

import torch

import processing_common as dc
from models_cnn import build_model, count_parameters


# ---- SETTINGS: change these, then run the script. Fill in ONE of PHOTOS_DIR / DATA_DIR, the other is None ----
CHECKPOINT = "runs_v4/tiny_64px_lr0.001/best.pt"                  # final ResNet
PHOTOS_DIR = None                                             # not our photos: the dataset
DATA_DIR = "/Users/emmaborchini/Downloads/asl_dataset"        # ASL-HG folder
SPLIT = "test"                                                # people 9-10, only once at the end
OUT_FILE = "predictions/tiny_v4_test.csv"                   # predictions CSV to write

def main():
    ckpt = torch.load(CHECKPOINT, map_location="cpu")
    classes = ckpt["classes"]
    model = build_model(ckpt["model_name"], len(classes), ckpt.get("dropout", 0.3))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()                                   # dropout off, batch norm uses its saved statistics

    torch.set_num_threads(1)
    # validation/test transform (only normalization, no augmentation), the one of this model
    transform = dc.resnet_val_transform if ckpt["model_name"] == "resnet18" else dc.val_transform
    if PHOTOS_DIR:
        ds = dc.load_photo_folder(PHOTOS_DIR, ckpt["img_size"], transform, cache=False)
    elif DATA_DIR:
        paths, labels = dc.person_split(DATA_DIR, SPLIT)
        ds = dc.ImageDataset(paths, labels, ckpt["img_size"], transform, cache=False)
    else:
        raise SystemExit("set PHOTOS_DIR or DATA_DIR in the SETTINGS")
    print(f"{len(ds)} images")

    rows, total_time = [], 0.0
    with torch.no_grad():
        for i in range(min(10, len(ds))):                # warm-up, not timed
            model(ds[i][0].unsqueeze(0))
        for i in range(len(ds)):
            t0 = time.perf_counter()
            x, y = ds[i]                                  # open + preprocess the file
            probs = torch.softmax(model(x.unsqueeze(0)), dim=1)[0]   # one image at a time, like the demo
            total_time += time.perf_counter() - t0
            conf, k = probs.max(0)
            rows.append({"path": ds.paths[i], "true": classes[y], "pred": classes[k.item()],
                         "confidence": round(conf.item(), 4)})

    out = Path(OUT_FILE)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "true", "pred", "confidence"])
        w.writeheader()
        w.writerows(rows)
    meta = {"model": f'{ckpt["model_name"]}_{ckpt["img_size"]}px',
            "n_params": count_parameters(model),
            "file_MB": round(os.path.getsize(CHECKPOINT) / 1e6, 3),
            "ms_per_image": round(1000 * total_time / max(len(ds), 1), 3)}
    Path(str(out) + ".meta.json").write_text(json.dumps(meta, indent=2))
    acc = sum(r["true"] == r["pred"] for r in rows) / max(len(rows), 1)
    print(f"accuracy {acc:.3f}  ({meta['ms_per_image']} ms per image)   saved {out}")


if __name__ == "__main__":
    main()
