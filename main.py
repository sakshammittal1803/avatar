from fastapi import FastAPI, UploadFile, File
from preprocess import crop_face
from utils import call_avatar_model
import uuid, os

app = FastAPI()

@app.get("/")
async def root():
    return {"message": "Avatar API is running! Use POST /api/avatar to upload an image."}

@app.post("/api/avatar")
async def avatar(file: UploadFile = File(...), style: str = "cartoon"):
    img_bytes = await file.read()

    # Step 1: preprocess (crop face)
    face_bytes = crop_face(img_bytes)
    if face_bytes is None:
        return {"ok": False, "error": "No face detected"}

    # Step 2: call model
    result = call_avatar_model(face_bytes, style)

    # Step 3: store result link (simplified)
    file_id = str(uuid.uuid4())
    out_path = f"results/{file_id}.json"
    os.makedirs("results", exist_ok=True)
    with open(out_path,"w") as f:
        f.write(str(result))

    return {"ok": True, "result_file": out_path}
