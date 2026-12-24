import gradio as gr
from PIL import Image
from transformers import pipeline

MODEL_ID = "robertbschuette/Alphabet-Sign-Language-Detection"
classifier = pipeline("image-classification", model=MODEL_ID)


def predict_sign(image):
    if image is None:
        return {}
    pil_img = Image.fromarray(image).convert("RGB")
    results = classifier(pil_img)
    return {item["label"]: float(item["score"]) for item in results}


demo = gr.Interface(
    fn=predict_sign,
    inputs=gr.Image(sources=["webcam", "upload"], type="numpy", label="Hand Sign"),
    outputs=gr.Label(num_top_classes=5, label="Predicted Sign"),
    title="Sign Language Alphabet Recognition",
    description="Upload a photo or capture a frame from your webcam to classify alphabet signs.",
)

if __name__ == "__main__":
    demo.launch()




# import gradio as gr

# with gr.Blocks() as demo:
#     with gr.Row():
#         with gr.Column():
#             input_img = gr.Image(label="Input", sources="webcam")
#         with gr.Column():
#             output_img = gr.Image(label="Output")
#         input_img.stream(lambda s: s, input_img, output_img, time_limit=15, stream_every=0.1, concurrency_limit=30)

# if __name__ == "__main__":

#     demo.launch()

# import gradio as gr

# def greet(name, intensity):
#     return "Hello, " + name + "!" * int(intensity)

# demo = gr.Interface(
#     fn=greet,
#     inputs=["text", "slider"],
#     outputs=["text"],
#     api_name="predict"
# )

# demo.launch()


# import numpy as np
# import gradio as gr

# def sepia(input_img):
#     sepia_filter = np.array([
#         [0.393, 0.769, 0.189],
#         [0.349, 0.686, 0.168],
#         [0.272, 0.534, 0.131]
#     ])
#     sepia_img = input_img.dot(sepia_filter.T)
#     sepia_img /= sepia_img.max()
#     return sepia_img

# demo = gr.Interface(sepia, gr.Image(), "image", api_name="predict")
# demo.launch()

