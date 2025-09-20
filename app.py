import gradio as gr
from avatar.utils import call_avatar_model, crop_face_from_bytes
import numpy as np
import cv2

# Main Gradio function
def generate_avatar_description(image, style):
    if image is None:
        return "❌ No image uploaded", ""

    # Convert the numpy array to bytes
    _, buf = cv2.imencode(".png", image)
    img_bytes = buf.tobytes()

    cropped_bytes = crop_face_from_bytes(img_bytes)
    if cropped_bytes is None:
        return "❌ No face detected", ""

    description = call_avatar_model(cropped_bytes, style)

    if not description:
        return "⚠️ Generation failed", ""

    return "✅ Description generated!", description

# Build Gradio UI
demo = gr.Interface(
    fn=generate_avatar_description,
    inputs=[
        gr.Image(type="numpy", label="Upload a photo"),
        gr.Dropdown(["cartoon", "anime", "pixel art", "comic"], label="Style")
    ],
    outputs=[
        gr.Textbox(label="Status"),
        gr.Textbox(label="Avatar Description")
    ],
    title="Avatar Description Generator",
    description="Upload your photo and generate a description for a custom avatar using the Gemini API."
)

if __name__ == "__main__":
    demo.launch()
