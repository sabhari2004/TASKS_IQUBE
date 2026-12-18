import io
import os
import sys
import json
import time
from contextlib import asynccontextmanager

import numpy as np
from PIL import Image, UnidentifiedImageError
from fastapi import FastAPI, File, HTTPException, UploadFile

# Allow importing pure-Python tf_keras bundled in task2/_deps
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEPS_DIR = os.path.join(ROOT_DIR, "task2", "_deps")
if os.path.isdir(DEPS_DIR) and DEPS_DIR not in sys.path:
    sys.path.insert(0, DEPS_DIR)

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_USE_LEGACY_KERAS"] = "1"
import tf_keras as keras

MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(ROOT_DIR, "task2", "efficientnet_b0_metal_nut.h5"))
METRICS_PATH = os.path.join(ROOT_DIR, "task2", "metrics.json")
ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
IMG_SIZE = 224

state = {"model": None, "threshold": 0.49}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the trained Task 2 model and threshold once at startup
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, encoding="utf-8") as f:
            state["threshold"] = float(json.load(f).get("chosen_threshold", 0.49))
    state["model"] = keras.models.load_model(MODEL_PATH, compile=False)
    yield
    state["model"] = None


app = FastAPI(title="Metal Nut Defect Classifier API", lifespan=lifespan)


@app.get("/health")
def health():
    return {
        "status": "ok" if state["model"] is not None else "loading",
        "model_loaded": state["model"] is not None,
        "threshold": state["threshold"],
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")

    # 1. Validate file extension and MIME type
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=415, detail=f"Unsupported file format '{ext}'. Use PNG, JPG, BMP, or WEBP.")
    if file.content_type and not (file.content_type.startswith("image/") or file.content_type == "application/octet-stream"):
        raise HTTPException(status_code=415, detail=f"Unsupported content type '{file.content_type}'. Upload an image.")

    # 2. Read and decode image safely
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="File is not a valid or readable image.")

    # 3. Run inference and time it
    try:
        t0 = time.perf_counter()
        batch = np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)
        prob_defect = float(state["model"].predict(batch, verbose=0)[0][0])
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")

    is_defective = prob_defect >= state["threshold"]
    confidence = prob_defect if is_defective else (1.0 - prob_defect)
    return {
        "prediction": "defective" if is_defective else "good",
        "confidence": round(confidence, 4),
        "inference_time_ms": elapsed_ms,
    }
