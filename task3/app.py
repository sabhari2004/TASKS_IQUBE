import os                      # Reads an optional API_URL setting from the environment
import requests                # Sends the uploaded image to our FastAPI server
import streamlit as st         # Turns this short Python script into a web page

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")  # Address where api.py is running

st.set_page_config(page_title="Metal Nut Defect Inspector", page_icon="🔩")  # Page title and icon in browser tab
st.title("Metal Nut Defect Classifier")
st.write("Upload an image of a metal nut to check whether it is **good** or **defective**.")

# File upload box matching the image types allowed by api.py
uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "bmp", "webp"])

if uploaded is not None:
    st.image(uploaded, caption=uploaded.name, width=320)   # Show a preview of the uploaded image

    if st.button("Inspect Part", type="primary"):
        with st.spinner("Calling FastAPI prediction service..."):
            try:
                # Send the image file to POST /predict
                files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "image/png")}
                resp = requests.post(f"{API_URL}/predict", files=files, timeout=30)
            except requests.RequestException as err:
                st.error(f"Could not reach API at {API_URL}: {err}")  # Tell user if FastAPI isn't started yet
                st.stop()

        if resp.status_code != 200:
            # Show the error message returned by FastAPI
            st.error(f"API error ({resp.status_code}): {resp.json().get('detail', resp.text)}")
        else:
            data = resp.json()                               # Read JSON: prediction, confidence, inference_time_ms
            verdict = data["prediction"].upper()
            conf = data["confidence"] * 100
            ms = data["inference_time_ms"]

            if data["prediction"] == "defective":
                st.error(f"Verdict: **{verdict}** (Confidence: {conf:.1f}% | {ms} ms)")    # Red alert for defective
            else:
                st.success(f"Verdict: **{verdict}** (Confidence: {conf:.1f}% | {ms} ms)")  # Green alert for good
            st.json(data)                                    # Also show the raw JSON reply
