import io                                                    # Wrap raw uploaded bytes as an in-memory file for PIL
import os                                                    # Build file paths and check file extensions
import sys                                                   # Add Task 2's pure-Python tf_keras folder if present
import json                                                  # Read the threshold chosen in Task 2 (metrics.json)
import time                                                  # Measure prediction latency in milliseconds
from contextlib import asynccontextmanager                   # Run startup/shutdown logic once around app lifetime

import numpy as np                                           # Convert PIL images into float32 model input arrays
from PIL import Image, UnidentifiedImageError                # Decode and validate uploaded images safely
from fastapi import FastAPI, File, HTTPException, UploadFile # FastAPI framework, upload type, and HTTP error responses

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Repository root (c:\...\Tasks)
DEPS_DIR = os.path.join(ROOT_DIR, "task2", "_deps")                     # Bundled pure-Python tf_keras directory
if os.path.isdir(DEPS_DIR) and DEPS_DIR not in sys.path:
    sys.path.insert(0, DEPS_DIR)                                        # Ensure tf_keras imports cleanly without optree._C

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"                                # Silence TF startup info logs
os.environ["TF_USE_LEGACY_KERAS"] = "1"                                 # Match Task 2's tf_keras format
import tf_keras as keras                                                # Load the saved .h5 EfficientNet-B0 model

MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(ROOT_DIR, "task2", "efficientnet_b0_metal_nut.h5"))
METRICS_PATH = os.path.join(ROOT_DIR, "task2", "metrics.json")          # Holds validation-tuned threshold (0.49)
ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}               # Whitelist of supported image formats
IMG_SIZE = 224                                                          # Must match Task 2 training input size

state = {"model": None, "threshold": 0.49}                              # Shared app state loaded once at startup


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup: load threshold & model once so requests don't waste seconds reloading weights
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, encoding="utf-8") as f:
            state["threshold"] = float(json.load(f).get("chosen_threshold", 0.49))
    state["model"] = keras.models.load_model(MODEL_PATH, compile=False)  # compile=False is faster for inference-only
    yield                                                                # Serve requests while model stays in memory
    state["model"] = None                                                # Release reference cleanly on shutdown


app = FastAPI(title="Metal Nut Defect Classifier API", lifespan=lifespan)


@app.get("/health")
def health():
    # Lightweight readiness endpoint for monitoring or UI startup checks
    return {
        "status": "ok" if state["model"] is not None else "loading",
        "model_loaded": state["model"] is not None,
        "threshold": state["threshold"],
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")  # Service not ready

    # 1. Reject non-image extensions and MIME types before decoding bytes
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=415, detail=f"Unsupported file format '{ext}'. Use PNG, JPG, BMP, or WEBP.")
    if file.content_type and not (file.content_type.startswith("image/") or file.content_type == "application/octet-stream"):
        raise HTTPException(status_code=415, detail=f"Unsupported content type '{file.content_type}'. Upload an image.")

    # 2. Read bytes and verify the payload is actually a readable image (handles corrupted files)
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        # Convert to 3-channel RGB and resize to 224x224 matching Task 2 preprocessing
        img = Image.open(io.BytesIO(raw)).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="File is not a valid or readable image.")

    # 3. Run model forward pass and measure inference time
    try:
        t0 = time.perf_counter()                                         # High-resolution timer start
        batch = np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)  # Shape (1, 224, 224, 3), values in 0..255
        prob_defect = float(state["model"].predict(batch, verbose=0)[0][0])  # Sigmoid probability of being defective
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))       # Convert seconds to whole milliseconds
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")  # Return clean error without crashing API

    # 4. Apply Task 2's chosen threshold (0.49) and report confidence in the predicted class
    is_defective = prob_defect >= state["threshold"]
    confidence = prob_defect if is_defective else (1.0 - prob_defect)
    return {
        "prediction": "defective" if is_defective else "good",
        "confidence": round(confidence, 4),
        "inference_time_ms": elapsed_ms,
    }
