"""
STEP 4 - Use a trained CNN (small CNN or ResNet18) to recognise OUR photos (the test set).

The same script works for every CNN: it reads from the checkpoint which network it is
(name, image size), so we only change the settings below.

It saves:
    predictions CSV:  path, true, pred      (pred is EMPTY if a model gives no answer, e.g. MediaPipe finds no hand)
Every model of the project (CNNs, MLP, GNN) saves these two files, so 05_evaluate.py compares all of them in the same way.

How to run it: change the settings below and run
    python 04_predict_cnn.py
"""

import os
import time
import pandas as pd
import torch

import processing_common as dc
from models_cnn import build_model, count_parameters


# ---------------- Settings ----------------
checkpoint_file = "best_small.pt"                       # the network saved by 03_train_cnn.py or 03_train_resnet.py in base a quale usiamo
photos_dir = "our_photos"                               # our photos: one sub-folder per letter (A/, B/, ...)
predictions_file = "predictions/small_ourphotos.csv"    # where the predictions are saved


# ---------------- Load the trained network ----------------
checkpoint = torch.load(checkpoint_file, map_location="cpu")   # map_location="cpu": works on every computer
classes = checkpoint["classes"]

model = build_model(checkpoint["model_name"], len(classes))   # rebuild the same network (empty)...
model.load_state_dict(checkpoint["state_dict"])               # ...and put the learned weights inside
model.eval()                                                  # evaluation mode

torch.set_num_threads(1)    # every model is timed in the same way: cpu with 1 thread


# ---------------- Our photos (the test set) ----------------
# only normalization, no augmentation (the one of this model)
if checkpoint["model_name"] == "resnet18":
    transform = dc.resnet_val_transform #per la resnet
else:
    transform = dc.val_transform 

test_data = dc.load_photo_folder(photos_dir, checkpoint["img_size"], transform, cache=False)
print(f"Number of photos: {len(test_data)}")


# ---------------- Predictions for all the photos  ----------------
true_letters = []
predicted_letters = []
start = time.time()

with torch.no_grad():
    for i in range(len(test_data)):
        x, y = test_data[i]                       # open and prepare the photo
        pred = model(x.unsqueeze(0))              # one image at a time, like the final app
        true_letters.append(classes[y])
        predicted_letters.append(classes[pred[0].argmax(0)])

time_per_image = (time.time() - start) / len(test_data)


# ---------------- Save the predictions ----------------
os.makedirs("predictions", exist_ok=True)     # create the folder if it does not exist

predictions = pd.DataFrame({"path": test_data.paths, "true": true_letters, "pred": predicted_letters})
predictions.to_csv(predictions_file, index=False)

print(f"Number of parameters: {count_parameters(model)}")
print(f"File size: {os.path.getsize(checkpoint_file) / 1e6:.2f} MB")
print(f"Time per image: {1000 * time_per_image:.2f} ms")