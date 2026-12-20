import base64
import binascii
import io
import os
import threading
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model" / "concrete_crack_model.tflite"
IMG_SIZE = (150, 150)
MAX_IMAGE_BYTES = 15 * 1024 * 1024

# The model runs with LiteRT (TensorFlow Lite), which needs far less memory than
# full TensorFlow. Create it with train.py, then export_tflite.py.
interpreter = Interpreter(model_path=str(MODEL_PATH))
interpreter.allocate_tensors()
INPUT_INDEX = interpreter.get_input_details()[0]["index"]
OUTPUT_INDEX = interpreter.get_output_details()[0]["index"]
model_lock = threading.Lock()  # the interpreter is not thread-safe


def crack_probability(img: Image.Image) -> float:
    arr = np.asarray(img.resize(IMG_SIZE, Image.Resampling.BILINEAR), dtype=np.float32)[None] / 255.0
    with model_lock:
        interpreter.set_tensor(INPUT_INDEX, arr)
        interpreter.invoke()
        return float(interpreter.get_tensor(OUTPUT_INDEX)[0][0])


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


@app.get("/healthz")
def healthz():
    return {"status": "ok"}


@app.post("/predict")
def predict(req: PredictRequest):
    p_crack = crack_probability(decode_image(req.image))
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
