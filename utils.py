import google.generativeai as genai
import os
from PIL import Image
import io
import cv2
import numpy as np
import mediapipe as mp

# Configure the Gemini API
# Make sure to set the GEMINI_API_KEY environment variable.
genai.configure(api_key=os.getenv("GEMINI_API_KEY"))

# Face crop utility
mp_face = mp.solutions.face_mesh.FaceMesh(static_image_mode=True)

def crop_face_from_bytes(img_bytes: bytes):
    """Crops a face from an image provided as bytes."""
    nparr = np.frombuffer(img_bytes, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if image is None:
        return None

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

    _, buf = cv2.imencode(".png", crop)
    return buf.tobytes()

def call_avatar_model(img_bytes: bytes, style="anime"):
    """
    Generates a description for an avatar using the Gemini API.

    NOTE: The Gemini API with the 'gemini-pro-vision' model can understand
    images and generate text, but it does not generate images. This function
    will return a text description of what the avatar should look like.

    Args:
        img_bytes: The input image in bytes.
        style: The desired style of the avatar.

    Returns:
        A string containing the generated description.
    """
    # Create a GenerativeModel object for the gemini-pro-vision model
    model = genai.GenerativeModel('gemini-pro-vision')

    # Create a PIL Image object from the image bytes
    img = Image.open(io.BytesIO(img_bytes))

    # The prompt for the model
    prompt = f"Describe an {style} style avatar based on this image. The description should include details for a vibrant, abstract background, animated outlines, and a professional look."

    # Generate content using the model
    response = model.generate_content([prompt, img])

    return response.text
