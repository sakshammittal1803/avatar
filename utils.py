import requests, base64, os

API_TOKEN = os.getenv("REPLICATE_API_TOKEN")

def call_avatar_model(img_bytes: bytes, style="cartoon"):
    url = "https://api.replicate.com/v1/predictions"
    headers = {"Authorization": f"Token {API_TOKEN}", "Content-Type": "application/json"}
    img_b64 = base64.b64encode(img_bytes).decode()

    payload = {
        "version": "stability-ai/stable-diffusion-2",  # change to your model version
        "input": {
            "image": f"data:image/png;base64,{img_b64}",
            "prompt": f"{style} avatar, clean lines, bright colors"
        }
    }
    url = "http://127.0.0.1:8000/api/avatar"
    files = {"file": open("test.jpg", "rb")}
    data = {"style": "cartoon"}

    res = requests.post(url, files=files, data=data)
    print(res.json())

    r = requests.post(url, headers=headers, json=payload)
    return r.json()
