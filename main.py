import base64
import binascii
import io
import os
from pathlib import Path

import numpy as np
import tensorflow as tf
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "concrete_crack_model.keras"
IMG_SIZE = (150, 150)
MAX_IMAGE_BYTES = 15 * 1024 * 1024

# Optional: fetch the model from Google Drive when it isn't present (e.g. on Render).
FILE_ID = os.environ.get("MODEL_DRIVE_ID")
if FILE_ID and not MODEL_PATH.exists():
    import gdown

    MODEL_PATH.parent.mkdir(exist_ok=True)
    gdown.download(f"https://drive.google.com/uc?id={FILE_ID}", str(MODEL_PATH), quiet=False)

model = tf.keras.models.load_model(MODEL_PATH)

app = FastAPI(title="Concrete Crack Detection")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
templates = Jinja2Templates(directory=BASE_DIR / "templates")


class PredictRequest(BaseModel):
    image: str  # data URL ("data:image/png;base64,...") or bare base64


def decode_image(data: str) -> Image.Image:
    encoded = data.split(",", 1)[1] if data.startswith("data:") else data
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(400, "Image is not valid base64.")
    if len(raw) > MAX_IMAGE_BYTES:
        raise HTTPException(413, "Image is larger than 15 MB.")
    try:
        return Image.open(io.BytesIO(raw)).convert("RGB")
    except UnidentifiedImageError:
        raise HTTPException(400, "Could not read the image.")


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    return templates.TemplateResponse(request, "index.html")


@app.post("/predict")
def predict(req: PredictRequest):
    img = decode_image(req.image).resize(IMG_SIZE)
    arr = np.asarray(img, dtype=np.float32)[None] / 255.0
    p_crack = float(model.predict(arr, verbose=0)[0][0])
    is_crack = p_crack >= 0.5
    return {
        "crack": is_crack,
        "label": "Crack Detected" if is_crack else "No Crack",
        "probability_crack": round(p_crack, 4),
        "confidence": round((p_crack if is_crack else 1 - p_crack) * 100, 1),
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
