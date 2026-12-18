import os                      # Read optional API_URL override from environment
import requests                # Send HTTP POST requests with image bytes to the FastAPI backend
import streamlit as st         # Build the interactive web demo UI in pure Python

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")  # FastAPI server address

st.set_page_config(page_title="Metal Nut Defect Inspector", page_icon="🔩")  # Browser tab title/icon
st.title("Metal Nut Defect Classifier")
st.write("Upload an image of a metal nut to check whether it is **good** or **defective**.")

# File picker restricted to the same formats accepted by api.py
uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "bmp", "webp"])

if uploaded is not None:
    st.image(uploaded, caption=uploaded.name, width=320)   # Preview uploaded image immediately

    if st.button("Inspect Part", type="primary"):
        with st.spinner("Calling FastAPI prediction service..."):
            try:
                # Package file bytes as multipart/form-data under field name "file"
                files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "image/png")}
                resp = requests.post(f"{API_URL}/predict", files=files, timeout=30)
            except requests.RequestException as err:
                st.error(f"Could not reach API at {API_URL}: {err}")  # Friendly error if FastAPI isn't running
                st.stop()

        if resp.status_code != 200:
            # Show validation/server error message returned by FastAPI
            st.error(f"API error ({resp.status_code}): {resp.json().get('detail', resp.text)}")
        else:
            data = resp.json()                               # Parse {"prediction", "confidence", "inference_time_ms"}
            verdict = data["prediction"].upper()
            conf = data["confidence"] * 100
            ms = data["inference_time_ms"]

            if data["prediction"] == "defective":
                st.error(f"Verdict: **{verdict}** (Confidence: {conf:.1f}% | {ms} ms)")    # Red banner for defects
            else:
                st.success(f"Verdict: **{verdict}** (Confidence: {conf:.1f}% | {ms} ms)")  # Green banner for good parts
            st.json(data)                                    # Display raw JSON response for clarity
