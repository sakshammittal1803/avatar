import gradio as gr
import os, requests, base64, cv2, numpy as np
from dotenv import load_dotenv
import mediapipe as mp

# Load .env file
load_dotenv()
API_TOKEN = os.getenv("REPLICATE_API_TOKEN")

# Face crop utility (from preprocess.py)
mp_face = mp.solutions.face_mesh.FaceMesh(static_image_mode=True)

def crop_face(image):
    h, w, _ = image.shape
    results = mp_face.process(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if not results.multi_face_landmarks:
        return None
    lm = results.multi_face_landmarks[0].landmark
    xs = [p.x for p in lm]; ys = [p.y for p in lm]
    x1,y1 = int(min(xs)*w)-20, int(min(ys)*h)-20
    x2,y2 = int(max(xs)*w)+20, int(max(ys)*h)+20
    crop = image[max(0,y1):min(h,y2), max(0,x1):min(w,x2)]
    crop = cv2.resize(crop, (512,512))
    return crop

# Model call (Replicate API)
def call_avatar_model(img, style="cartoon"):
    if img is None:
        return None

    _, buf = cv2.imencode(".png", img)
    img_bytes = buf.tobytes()
    img_b64 = base64.b64encode(img_bytes).decode()

    url = "https://api.replicate.com/v1/predictions"
    headers = {"Authorization": f"Token {API_TOKEN}", "Content-Type": "application/json"}
    payload = {
        "version": "stability-ai/stable-diffusion-2",  # change model version if needed
        "input": {
            "image": f"data:image/png;base64,{img_b64}",
            "prompt": f"{style} avatar, clean lines, vibrant colors"
        }
    }
    r = requests.post(url, headers=headers, json=payload)
    data = r.json()
    
    # Replicate returns a URL in 'output'
    if "output" in data and data["output"]:
        out_url = data["output"][0]
        out_img = requests.get(out_url).content
        nparr = np.frombuffer(out_img, np.uint8)
        return cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    else:
        return None

# Main Gradio function
def generate_avatar(image, style):
    cropped = crop_face(image)
    if cropped is None:
        return "❌ No face detected", None
    out_img = call_avatar_model(cropped, style)
    if out_img is None:
        return "⚠️ Generation failed", None
    return "✅ Avatar generated!", out_img

# Build Gradio UI
demo = gr.Interface(
    fn=generate_avatar,
    inputs=[
        gr.Image(type="numpy", label="Upload a photo"),
        gr.Dropdown(["cartoon", "anime", "pixel art", "comic"], label="Style")
    ],
    outputs=[
        gr.Textbox(label="Status"),
        gr.Image(type="numpy", label="Avatar Output")
    ],
    title="Avatar Builder",
    description="Upload your photo and generate a custom avatar automatically."
)

if __name__ == "__main__":
    demo.launch()
