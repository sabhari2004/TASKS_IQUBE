import io                                                    # Turns raw file bytes into a fake file for Pillow to read
import os                                                    # Builds file paths and reads file extensions
import sys                                                   # Lets Python find our local tf_keras folder
import json                                                  # Reads the cutoff threshold saved in Task 2
import time                                                  # Measures how many milliseconds a prediction takes
from contextlib import asynccontextmanager                   # Runs code once when the server starts and stops

import numpy as np                                           # Converts the image into a number array for the model
from PIL import Image, UnidentifiedImageError                # Opens uploaded images and catches broken files
from fastapi import FastAPI, File, HTTPException, UploadFile # Web API tools and clear HTTP error responses

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # Main Tasks folder
DEPS_DIR = os.path.join(ROOT_DIR, "task2", "_deps")                     # Local tf_keras folder from Task 2
if os.path.isdir(DEPS_DIR) and DEPS_DIR not in sys.path:
    sys.path.insert(0, DEPS_DIR)                                        # Make sure Python finds tf_keras

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"                                # Hide noisy TensorFlow startup messages
os.environ["TF_USE_LEGACY_KERAS"] = "1"                                 # Match Task 2's Keras version
import tf_keras as keras                                                # Loads our saved Task 2 model

MODEL_PATH = os.getenv("MODEL_PATH", os.path.join(ROOT_DIR, "task2", "efficientnet_b0_metal_nut.h5"))
METRICS_PATH = os.path.join(ROOT_DIR, "task2", "metrics.json")          # File with our saved cutoff (0.49)
ALLOWED_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}               # Only allow common image file types
IMG_SIZE = 224                                                          # Same image size used during training

state = {"model": None, "threshold": 0.49}                              # Holds the loaded model in memory


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the threshold and model ONCE at startup so requests stay fast
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, encoding="utf-8") as f:
            state["threshold"] = float(json.load(f).get("chosen_threshold", 0.49))
    state["model"] = keras.models.load_model(MODEL_PATH, compile=False)  # No training needed, so skip compile
    yield                                                                # Keep the model ready while API runs
    state["model"] = None                                                # Clean up when server stops


app = FastAPI(title="Metal Nut Defect Classifier API", lifespan=lifespan)


@app.get("/health")
def health():
    # Simple check to confirm the API is alive and the model is loaded
    return {
        "status": "ok" if state["model"] is not None else "loading",
        "model_loaded": state["model"] is not None,
        "threshold": state["threshold"],
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if state["model"] is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet.")  # Server still starting

    # 1. Check the file name and type before reading the image
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=415, detail=f"Unsupported file format '{ext}'. Use PNG, JPG, BMP, or WEBP.")
    if file.content_type and not (file.content_type.startswith("image/") or file.content_type == "application/octet-stream"):
        raise HTTPException(status_code=415, detail=f"Unsupported content type '{file.content_type}'. Upload an image.")

    # 2. Read the uploaded bytes and make sure it's really a valid image
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")
    try:
        # Convert to RGB and resize to 224x224 so it matches how the model was trained
        img = Image.open(io.BytesIO(raw)).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="File is not a valid or readable image.")

    # 3. Run the model and time how long it takes
    try:
        t0 = time.perf_counter()                                         # Start timer
        batch = np.expand_dims(np.asarray(img, dtype=np.float32), axis=0)  # Add batch dimension: (1, 224, 224, 3)
        prob_defect = float(state["model"].predict(batch, verbose=0)[0][0])  # Model score between 0 and 1
        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))       # Time taken in milliseconds
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference failed: {exc}")  # Return error safely without crashing

    # 4. Decide good vs defective using Task 2's cutoff (0.49)
    is_defective = prob_defect >= state["threshold"]
    confidence = prob_defect if is_defective else (1.0 - prob_defect)  # Show confidence in whichever label won
    return {
        "prediction": "defective" if is_defective else "good",
        "confidence": round(confidence, 4),
        "inference_time_ms": elapsed_ms,
    }
