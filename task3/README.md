Task 3 Report: Live Prediction API and Demo App
==============================================

1. Executive Summary
--------------------
Task 3 packages the trained Task 2 model (efficientnet_b0_metal_nut.h5) into a production-style FastAPI web service with an interactive Streamlit demo webpage. The service loads the model once at startup, validates uploaded files safely, and returns JSON predictions with verdict, confidence, and inference latency in milliseconds.

2. Visual Workflow
------------------

![Task 3 Workflow](workflow.png)

Summary Flow (Plain View):
  Step 1: Start FastAPI backend (loads EfficientNetB0 model and 0.49 threshold once)
     |
     v
  Step 2: Launch Streamlit demo page in web browser
     |
     v
  Step 3: Operator uploads a metal nut photo and clicks Inspect Part
     |
     v
  Step 4: API validates file extension, MIME type, and Pillow decoding (415/400 on bad files)
     |
     v
  Step 5: Resize image to 224 by 224 and run inference against cutoff 0.49
     |
     v
  Step 6: Return JSON {prediction, confidence, inference_time_ms} and show colored banner

3. Beginner Concepts Explained Simply
-------------------------------------
1. What is an API?
   An API lets different programs talk to each other over HTTP. Our FastAPI server stays running in the background and listens for uploaded photos at POST /predict, then replies with structured JSON.

2. Why load the model once at startup?
   Loading a neural network from disk takes seconds. Using FastAPI's lifespan startup hook loads it once into memory so every request stays fast.

3. Why validate inputs strictly?
   If someone uploads a text file or corrupted image, the server returns a clear HTTP 415 or 400 error message rather than crashing.

4. Project Files
----------------
1. api.py: FastAPI app exposing GET /health and POST /predict.
2. app.py: Streamlit frontend that calls POST /predict and renders the verdict and confidence.
3. requirements.txt: Pinned dependencies for reproducible setup in under 10 minutes.

5. Why We Chose This Method Instead of Alternatives
---------------------------------------------------
1. FastAPI startup lifespan loading vs. loading inside /predict:
   Loading inside /predict would waste 1 to 2 seconds per request. Startup loading serves requests immediately and keeps the API responsive.

2. Decoupled FastAPI + Streamlit vs. putting the model directly inside Streamlit:
   Separating the API from the UI lets automated factory scripts, curl commands, and web frontends all share one reliable inference service.

3. Multi-step validation (extension, MIME type, Pillow verify) vs. trusting file names:
   Prevents renamed non-images or empty/corrupted uploads from causing unhandled server exceptions.

6. Quick Setup Guide (Under 10 Minutes)
---------------------------------------
1. Install pinned dependencies inside a Python virtual environment:

    pip install -r requirements.txt

   Ensure ../task2/efficientnet_b0_metal_nut.h5 exists (run python ../task2/train_eval.py if needed).

2. Start the FastAPI service (Terminal 1, inside task3):

    uvicorn api:app --host 127.0.0.1 --port 8000

3. Start the Streamlit webpage (Terminal 2, inside task3):

    streamlit run app.py

   Open the local URL printed in the terminal (usually http://localhost:8501).

7. API Usage Examples (curl)
----------------------------
Check service health:

    curl http://127.0.0.1:8000/health

Predict on an image:

    curl -X POST "http://127.0.0.1:8000/predict" -F "file=@../task2/data/metal_nut/test/bent/000.png"

Example JSON response:

    {
      "prediction": "defective",
      "confidence": 1.0,
      "inference_time_ms": 197
    }

8. Demo Video
-------------
Add your 2 to 3 minute screen recording link here showing /health, /predict, one correct prediction, and one borderline or mistake example.
