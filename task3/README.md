# Task 3: Metal Nut Prediction API & Demo Website (Beginner-Friendly Guide)

## What Is This Task About? (Zero Prior Knowledge Needed)
In Task 2, our AI model lived inside a training script. In Task 3, we turn that saved model into a **live software service**:
1. **FastAPI (`api.py`):** A background web server that waits for image uploads, checks them, runs the Task 2 model, and replies with JSON (`prediction`, `confidence`, `inference_time_ms`).
2. **Streamlit (`app.py`):** A simple webpage where anyone can drag-and-drop a photo, click **Inspect Part**, and see the result without writing code.

---

## Step-by-Step Workflow

```mermaid
flowchart TD
    A["Step 1: Start FastAPI Server and Load Model Once"] --> B["Step 2: Open Streamlit Webpage in Browser"]
    B --> C["Step 3: User Uploads a Metal Nut Photo"]
    C --> D["Step 4: API Checks File Is a Valid Image"]
    D --> E["Step 5: Model Predicts Good or Defective"]
    E --> F["Step 6: Return Verdict, Confidence, and Time"]
```

---

## Files
- `api.py` — Web API with `GET /health` (checks server is ready) and `POST /predict` (accepts an image, rejects `.txt` or broken files with clear `415`/`400` errors, and returns JSON).
- `app.py` — Simple Streamlit webpage that sends the uploaded photo to `api.py` and shows a green (`GOOD`) or red (`DEFECTIVE`) banner.
- `requirements.txt` — Exact pinned library versions so anyone can install and run this in under 10 minutes.

---

## Quick Setup (< 10 Minutes)

1. **Install dependencies** (inside a Python virtual environment):
   ```bash
   pip install -r requirements.txt
   ```
   *(Make sure `../task2/efficientnet_b0_metal_nut.h5` exists; run `python ../task2/train_eval.py` if needed.)*

2. **Start the FastAPI backend** (Terminal 1, inside `task3/`):
   ```bash
   uvicorn api:app --host 127.0.0.1 --port 8000
   ```
   *(Note: `api.py` loads the model once on startup and automatically finds `../task2/_deps` if present.)*

3. **Start the Streamlit webpage** (Terminal 2, inside `task3/`):
   ```bash
   streamlit run app.py
   ```
   Open the local URL printed in the terminal (usually `http://localhost:8501`).

---

## Testing the API with `curl`

**1. Check if the service is healthy:**
```bash
curl http://127.0.0.1:8000/health
```

**2. Send a metal nut image for inspection:**
```bash
curl -X POST "http://127.0.0.1:8000/predict" -F "file=@../task2/data/metal_nut/test/bent/000.png"
```

Example JSON reply:
```json
{
  "prediction": "defective",
  "confidence": 1.0,
  "inference_time_ms": 197
}
```

**Demo Video:** _Add your 2–3 minute screen recording link here showing `/health`, `/predict`, one correct prediction, and one mistake/false-alarm example._
