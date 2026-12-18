Task 3 Report: Live Prediction Web Service and Demo App

Goal
In Task 2, our AI model only worked inside a training script. In Task 3, we wrap that saved model into a live web service (FastAPI) with a simple browser webpage on top (Streamlit) so anyone can upload a metal nut photo and instantly see whether it is good or defective.

Workflow Diagram

![Task 3 Workflow](workflow.png)

Basic Ideas for Complete Beginners

1. What is an API?
   An API is a messenger service that lets two programs talk to each other. Our FastAPI server waits in the background. When another program (or our Streamlit webpage) sends it a photo, it checks the photo with our Task 2 model and replies with a short JSON message containing the verdict, confidence, and speed in milliseconds.

2. Why load the model once at startup?
   Loading a deep learning model from disk takes a few seconds. Loading it once when the server turns on keeps every photo prediction fast.

3. Why validate uploaded files?
   If someone accidentally uploads a text document or a broken file instead of a photo, the server should politely reject it with a clear HTTP error (415 or 400) instead of crashing.

Files in Task 3

1. api.py: FastAPI backend with GET /health (reports server status) and POST /predict (checks the uploaded file, runs the Task 2 model with cutoff 0.49, and returns JSON).
2. app.py: Simple Streamlit webpage that lets a user upload an image, click Inspect Part, and view a green GOOD or red DEFECTIVE banner plus the raw JSON.
3. requirements.txt: Exact list of Python packages and versions needed to run Task 3 in under 10 minutes.

Why We Chose This Method Instead of Alternatives

1. FastAPI with startup loading instead of loading the model inside each request:
   Reloading the model on every upload would add seconds of delay to every single user click.

2. Keeping the Streamlit webpage separate from the FastAPI API instead of putting the model directly inside Streamlit:
   Separating them allows other factory software, scripts, or curl commands to call POST /predict directly while giving humans an easy browser UI.

3. Checking file extension, content type, and opening with Pillow instead of trusting the file name:
   Stops corrupted images or renamed non-image files from crashing the service.

How to Run This in Under 10 Minutes

1. Install required packages inside a virtual environment:

    pip install -r requirements.txt

   Make sure ../task2/efficientnet_b0_metal_nut.h5 exists (run python ../task2/train_eval.py if needed).

2. Start the FastAPI server (Terminal 1, inside task3):

    uvicorn api:app --host 127.0.0.1 --port 8000

3. Start the Streamlit webpage (Terminal 2, inside task3):

    streamlit run app.py

   Open the local web link printed in your terminal (usually http://localhost:8501).

Testing the API with curl

1. Check if the server is healthy:

    curl http://127.0.0.1:8000/health

2. Send a metal nut photo for inspection:

    curl -X POST "http://127.0.0.1:8000/predict" -F "file=@../task2/data/metal_nut/test/bent/000.png"

Example JSON response:

    {
      "prediction": "defective",
      "confidence": 1.0,
      "inference_time_ms": 197
    }

Demo Video
Add your 2 to 3 minute screen recording link here showing /health, /predict, one correct prediction, and one borderline or mistake example.
