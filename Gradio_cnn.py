"""
ASL letters from the webcam with our CNNs (based on Marcello's app, Gradio_webcam.py).
For every frame: MediaPipe finds the hand -> we crop it, as in the processed images -> the CNN reads the letter.
If a letter is held still it is added to the text, so we can write words and sentences.

How to run it:   python Gradio_cnn.py
"""
import time

import gradio as gr
import mediapipe as mp
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision import transforms

import processing_common as dc
from models_cnn import build_model

# ---- SETTINGS ----
CNN_FILES = {
    "ResNet18": "best_resnet18_finetune_processed.pt",
    "CNN medium": "runs_processed/medium_64px_lr0.001/best.pt",
    "CNN small": "runs_processed/small_64px_lr0.001/best.pt",
    "CNN tiny": "runs_processed/tiny_64px_lr0.001/best.pt",
}
MARGIN = 0.12        # space around the hand (20 pixels on a 300x300 photo in the processed images)
N_FRAMES = 3         # average of the last 3 frames, so the letter does not jump

HOLD_S = 1.5         # seconds: a letter held this long is written in the text
SPACE_S = 3.0        # seconds without the hand: a space is written
MIN_PROB = 0.3       # a letter is written only if the CNN is sure enough

# lines between the 21 points, to draw the hand
CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12],
          [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [17, 0]]


# ---------------- Load the CNNs ----------------
def load_cnn(path):
    ckpt = torch.load(path, map_location="cpu")
    model = build_model(ckpt["model_name"], len(ckpt["classes"]), ckpt.get("dropout", 0.3))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()                                      # dropout off
    return model, ckpt["img_size"]

cnns = {name: load_cnn(path) for name, path in CNN_FILES.items()}

hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
to_tensor = transforms.ToTensor()
last_probs = []                                       # probabilities of the last frames


# ---------------- Write the text ----------------
state = {"text": "", "current": None, "since": 0.0, "written": False}

def write(current):
    """current = letter seen now, or None if there is no hand. Adds the letter (or a space) to the text."""
    now = time.time()
    if current != state["current"]:                   # something changed: start to count again
        state["current"], state["since"], state["written"] = current, now, False
    seconds = now - state["since"]
    if not state["written"]:                          # every letter is written only once, until it changes
        if current is None and seconds >= SPACE_S:
            if state["text"] and not state["text"].endswith(" "):
                state["text"] += " "
            state["written"] = True
        elif current not in (None, "?") and seconds >= HOLD_S:
            state["text"] += current
            state["written"] = True
    return state["text"]

def add_space():
    state["text"] += " "
    return state["text"]

def delete_last():
    state["text"] = state["text"][:-1]
    return state["text"]

def clear_text():
    state["text"] = ""
    return state["text"]


# ---------------- One frame of the webcam ----------------
def predict(frame, name):
    if frame is None:
        return None, None, "Waiting for the webcam", {}, state["text"]
    rgb = np.ascontiguousarray(frame[:, ::-1])        # flip the frame, otherwise everything is mirrored
    image = Image.fromarray(rgb)

    # 1. find the hand: 21 points
    result = hands.process(rgb)
    if not result.multi_hand_landmarks:
        last_probs.clear()
        return image, None, "No hand", {}, write(None)
    x = np.array([p.x for p in result.multi_hand_landmarks[0].landmark]) * image.width
    y = np.array([p.y for p in result.multi_hand_landmarks[0].landmark]) * image.height

    # 2. crop the hand around the points, with a small margin
    margin = MARGIN * max(x.max() - x.min(), y.max() - y.min())
    left, right = max(0, int(x.min() - margin)), min(image.width, int(x.max() + margin))
    top, bottom = max(0, int(y.min() - margin)), min(image.height, int(y.max() + margin))
    if right <= left or bottom <= top:                # hand outside the picture
        last_probs.clear()
        return image, None, "No hand", {}, write(None)

    # 3. same preparation as in the training: black borders, resize, normalization
    model, img_size = cnns[name]
    hand = ImageOps.pad(image.crop((left, top, right, bottom)), (img_size, img_size), Image.BILINEAR)
    transform = dc.resnet_val_transform if name == "ResNet18" else dc.val_transform

    # 4. the CNN gives one probability per letter
    with torch.no_grad():
        scores = model(transform(to_tensor(hand)).unsqueeze(0))
    last_probs.append(scores.softmax(dim=1)[0])
    del last_probs[:-N_FRAMES]                        # keep only the last frames
    probs = torch.stack(last_probs).mean(dim=0)

    letter = dc.CLASSES[probs.argmax().item()]
    if probs.max().item() >= MIN_PROB:                # not sure enough: we do not write anything
        text = write(letter)
    else:
        text = write("?")

    # draw the hand
    draw = ImageDraw.Draw(image)
    points = list(zip(x.astype(int).tolist(), y.astype(int).tolist()))
    for chain in CHAINS:
        draw.line([points[i] for i in chain], fill="deepskyblue", width=3)
    for px, py in points:
        draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill="red")
    return image, hand, letter, dict(zip(dc.CLASSES, probs.tolist())), text


# ---------------- Gradio UI ----------------
with gr.Blocks(title="ASL webcam") as demo:
    gr.Markdown("# ASL Letters Recognition")
    model_name = gr.Dropdown(list(cnns), value="ResNet18", label="Model")
    with gr.Row():
        camera = gr.Image(sources=["webcam"], type="numpy", streaming=True, label="Webcam")
        hand_points = gr.Image(label="Landmarks", interactive=False)
        cnn_view = gr.Image(label="What the CNN sees", interactive=False)
    letter = gr.Textbox(label="Predicted Letter", interactive=False)
    text = gr.Textbox(label="Text", interactive=False)
    with gr.Row():
        space_button = gr.Button("Space")
        delete_button = gr.Button("Delete last")
        clear_button = gr.Button("Clear")
    ranking = gr.Label(label="First three predictions", num_top_classes=3)

    model_name.change(last_probs.clear)               # new model: forget the old frames
    camera.stream(predict, [camera, model_name], [hand_points, cnn_view, letter, ranking, text], concurrency_limit=1)
    space_button.click(add_space, outputs=text)
    delete_button.click(delete_last, outputs=text)
    clear_button.click(clear_text, outputs=text)

if __name__ == "__main__":
    demo.launch(inbrowser=True)