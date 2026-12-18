# Task 3: Metal Nut Defect Prediction API & Demo App

A lightweight **FastAPI** inference service + **Streamlit** demo UI using the fine-tuned `EfficientNetB0` model from [task2/](../task2).

## Files
- `api.py` — FastAPI app (`GET /health`, `POST /predict`), loads the model once at startup and validates image inputs (`400`/`415` on invalid files).
- `app.py` — Streamlit page that uploads an image to `/predict` and displays the verdict, confidence, and latency.
- `requirements.txt` — Pinned dependencies.

## Quick Setup (< 10 minutes)

1. **Install dependencies** (in a virtual environment):
   ```bash
   pip install -r requirements.txt
   ```
   *(Make sure `../task2/efficientnet_b0_metal_nut.h5` exists; run `python ../task2/train_eval.py` if needed.)*

2. **Start the FastAPI service** (Terminal 1, inside `task3/`):
   ```bash
   uvicorn api:app --host 127.0.0.1 --port 8000
   ```
   *(Note: if `TF_USE_LEGACY_KERAS` is needed, `api.py` sets it automatically and uses `../task2/_deps` if present.)*

3. **Start the Streamlit UI** (Terminal 2, inside `task3/`):
   ```bash
   streamlit run app.py
   ```
   Open the local URL printed by Streamlit (usually `http://localhost:8501`).

## API Usage (`curl`)

**Health check:**
```bash
curl http://127.0.0.1:8000/health
```

**Predict on an image:**
```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@../task2/data/metal_nut/test/bent/000.png"
```

Example response:
```json
{
  "prediction": "defective",
  "confidence": 0.9814,
  "inference_time_ms": 42
}
```

**Demo Video:** _Add your 2–3 minute screen recording link here showing `/health`, `/predict`, one correct prediction, and one borderline/mistake example (e.g., from `task2` validation false positives)._
