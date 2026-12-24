from itertools import combinations
from pathlib import Path
import gradio as gr
import mediapipe as mp
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import nn

LETTERS = list("ABCDEFGHIKLMNOPQRSTUVWXY")
# find all fingers
CHAINS = [[0, 1, 2, 3, 4], [0, 5, 6, 7, 8], [5, 9, 10, 11, 12],
          [9, 13, 14, 15, 16], [13, 17, 18, 19, 20], [17, 0]]


weights_path = Path(r"C:\Users\marce\Desktop\Deep Learning Project\Model weights\mlp_best.pth")
landmarker_path = Path.home() / ".cache" / "asl_hand_landmarker" / "hand_landmarker.task"


def load_mlp(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    state = checkpoint.get("model_state_dict", checkpoint)
    labels = checkpoint.get("class_names", LETTERS)
    weights = [w for key, w in state.items() if key.endswith(".weight")]

    if not weights or weights[0].shape[1] not in (63, 73):
        raise ValueError("Servono i pesi di un MLP con 63 o 73 input.")
    layers = []
    
    for weight in weights:
        if layers:
            layers.append(nn.ReLU())
        layers.append(nn.Linear(weight.shape[1], weight.shape[0]))
    
    model = nn.Sequential(*layers)
    
    model.load_state_dict({k.removeprefix("layers."): v for k, v in state.items()})
    if len(labels) != weights[-1].shape[0]:
        raise ValueError("Il numero di classi non corrisponde alle etichette ASL.")
    return model.eval(), labels, weights[0].shape[1]


def main():
    for path in (weights_path, landmarker_path):
        if not path.is_file():
            raise FileNotFoundError(f"File mancante: {path}")

    model, labels, n_inputs = load_mlp(weights_path)
    print(f"MLP caricato: {n_inputs} input, {len(labels)} lettere")

    vision = mp.tasks.vision
    options = vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(landmarker_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1
    )
    with vision.HandLandmarker.create_from_options(options) as detector:
        @torch.inference_mode()

        def predict(frame):
            if frame is None:
                return None, "In attesa della webcam", {}

            #flip the frame otherwise everything is mirrored
            frame = frame[:, ::-1]
            rgb = np.ascontiguousarray(frame, dtype=np.uint8)
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            if not result.hand_landmarks:
                return rgb, "Nessuna mano rilevata", {}

            height, width = rgb.shape[:2]
            points = np.array([[p.x, p.y, p.z] for p in result.hand_landmarks[0]],
                              dtype=np.float32)
            points *= [width, height, width]
            relative = points - points[0]
            scale = np.linalg.norm(relative, axis=1).max()
            if not np.isfinite(scale) or scale < 1e-6:
                return rgb, "Landmark non validi", {}
            relative /= scale
            vector = relative.flatten()
            if n_inputs == 73:
                distances = [np.linalg.norm(relative[a] - relative[b])
                             for a, b in combinations([4, 8, 12, 16, 20], 2)]
                vector = np.concatenate([vector, distances])
            scores = model(torch.from_numpy(vector).float().unsqueeze(0))
            probs = scores.softmax(dim=1)[0].tolist()

            overlay = Image.fromarray(rgb)
            draw = ImageDraw.Draw(overlay)
            xy = [tuple(map(int, point[:2])) for point in points]
            for chain in CHAINS:
                draw.line([xy[i] for i in chain], fill="deepskyblue", width=3)
            for x, y in xy:
                draw.ellipse((x-3, y-3, x+3, y+3), fill="red")
            return overlay, labels[np.argmax(probs)], dict(zip(labels, probs))
        
        # Gradio UI
        with gr.Blocks(title="ASL webcam") as demo:
            gr.Markdown("# ASL Letters Recognition")
            with gr.Row():
                camera = gr.Image(sources=["webcam"], type="numpy", streaming=True,
                                  label="Webcam")
                hand = gr.Image(label="Landmarks", interactive=False)
            letter = gr.Textbox(label="Predicted Letter", interactive=False)
            ranking = gr.Label(label="First three predictions", num_top_classes=3)
            camera.stream(predict, camera, [hand, letter, ranking],
                          stream_every=0.15, concurrency_limit=1)
        demo.launch(inbrowser=True, share=False)


if __name__ == "__main__":
    main()
