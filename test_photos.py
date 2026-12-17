"""
Quick test: for each photo in PHOTOS_DIR, the letter predicted by each trained model.
How to run it: change PHOTOS_DIR, then run
    python test_photos.py
"""

from pathlib import Path

import torch

import processing_common as dc
from models_cnn import build_model
from pillow_heif import register_heif_opener
register_heif_opener()                     # to open iPhone photos (.HEIC)

# ---- SETTINGS: change these, then run the script ----
PHOTOS_DIR = "/Users/emmaborchini/Downloads/foto_prova"   # folder with the photos (no sub-folders)
CHECKPOINTS = {
    "tiny":      "runs/tiny_64px_lr0.001/best.pt",
    "small":     "runs/small_64px_lr0.001/best.pt",
    "medium":    "runs/medium_64px_lr0.001/best.pt",
    "resnet18":  "best_resnet18_finetune.pt",
    "resnet_v3": "best_resnet18_finetune_v3.pt",
    "tiny_v2":   "runs_v2/tiny_96px_lr0.001/best.pt",
    "small_v2":  "runs_v2/small_96px_lr0.001/best.pt",
    "medium_v2": "runs_v2/medium_96px_lr0.001/best.pt",
    "tiny_v3": "runs_v3/tiny_96px_lr0.001/best.pt",
    "tiny_v4":   "runs_v4/tiny_64px_lr0.001/best.pt",
}


def load_model(checkpoint):
    """Load a network saved by the training scripts"""
    ckpt = torch.load(checkpoint, map_location="cpu")
    model = build_model(ckpt["model_name"], len(ckpt["classes"]), ckpt.get("dropout", 0.3))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()                           # dropout OFF, batch norm uses the saved statistics
    return model, ckpt


def predict(model, ckpt, transform, path):
    """Predicted letter and confidence for ONE photo"""
    x = transform(dc.to_tensor(dc.preprocess(path, ckpt["img_size"])))   # same preprocessing as training
    x = x.unsqueeze(0)                     # (3, H, W) -> (1, 3, H, W): a batch with one image
    with torch.no_grad():
        pred = model(x)
        probs = torch.softmax(pred, dim=1)
    k = pred[0].argmax(0).item()           # the predicted class is the one with the highest score
    return ckpt["classes"][k], probs[0, k].item()


# load only the models that are already trained
models = {}
for name in CHECKPOINTS:
    if Path(CHECKPOINTS[name]).exists():
        models[name] = load_model(CHECKPOINTS[name])
    else:
        print(f"{name}: not trained yet, skipped")

for path in sorted(Path(PHOTOS_DIR).iterdir()):
    if path.suffix.lower() not in (".jpg", ".jpeg", ".png", ".heic"):
        continue                           # skip hidden Mac files (.DS_Store) and other files
    print(f"\n{path.name}")
    for name in models:
        model, ckpt = models[name]
        if ckpt["model_name"] == "resnet18":
            transform = dc.resnet_val_transform     # 224 px, ImageNet normalization
        else:
            transform = dc.val_transform            # 64 px, normalization 0.5
        letter, conf = predict(model, ckpt, transform, str(path))
        print(f"  {name:9s} -> {letter} ({conf:.0%})")