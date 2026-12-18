# Task 3: Live Prediction API and Demo App

## Goal
Turn the trained Task 2 defect classifier into a live web service (`FastAPI`) with a simple browser demo (`Streamlit`) so anyone can upload a metal nut photo and receive a verdict, confidence score, and latency in milliseconds.

## Pictorial Workflow

![Task 3 Workflow](workflow.png)

## Files
- `api.py`: FastAPI backend with `GET /health` and `POST /predict`. Loads the model once when the server starts and validates uploaded files (returning clear `415` or `400` HTTP errors for non-images or corrupted files).
- `app.py`: Streamlit webpage where a user uploads a photo, clicks **Inspect Part**, and sees the prediction and JSON response.
- `requirements.txt`: Pinned package versions for reproducible setup.

## Quick Setup (Under 10 Minutes)

1. **Install dependencies** inside a Python virtual environment:
   ```bash
   pip install -r requirements.txt
   ```
   Make sure `../task2/efficientnet_b0_metal_nut.h5` exists (run `python ../task2/train_eval.py` if needed).

2. **Start the FastAPI backend** (Terminal 1, inside `task3/`):
   ```bash
   uvicorn api:app --host 127.0.0.1 --port 8000
   ```

3. **Start the Streamlit webpage** (Terminal 2, inside `task3/`):
   ```bash
   streamlit run app.py
   ```
   Open the local URL printed in the terminal (usually `http://localhost:8501`).

## Example API Requests (`curl`)

**1. Check service health:**
```bash
curl http://127.0.0.1:8000/health
```

**2. Predict on an image:**
```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@../task2/data/metal_nut/test/bent/000.png"
```

Example JSON response:
```json
{
  "prediction": "defective",
  "confidence": 1.0,
  "inference_time_ms": 197
}
```

**Demo Video:** Add your 2 to 3 minute screen recording link here showing `/health`, `/predict`, one correct prediction, and one borderline or mistake example.
