import os
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Metal Nut Defect Inspector", page_icon="🔩")
st.title("Metal Nut Defect Classifier")
st.write("Upload an image of a metal nut to check whether it is **good** or **defective**.")

uploaded = st.file_uploader("Choose an image", type=["png", "jpg", "jpeg", "bmp", "webp"])

if uploaded is not None:
    st.image(uploaded, caption=uploaded.name, width=320)

    if st.button("Inspect Part", type="primary"):
        with st.spinner("Calling FastAPI prediction service..."):
            try:
                files = {"file": (uploaded.name, uploaded.getvalue(), uploaded.type or "image/png")}
                resp = requests.post(f"{API_URL}/predict", files=files, timeout=30)
            except requests.RequestException as err:
                st.error(f"Could not reach API at {API_URL}: {err}")
                st.stop()

        if resp.status_code != 200:
            st.error(f"API error ({resp.status_code}): {resp.json().get('detail', resp.text)}")
        else:
            data = resp.json()
            verdict = data["prediction"].upper()
            conf = data["confidence"] * 100
            ms = data["inference_time_ms"]

            if data["prediction"] == "defective":
                st.error(f"Verdict: **{verdict}** (Confidence: {conf:.1f}% | {ms} ms)")
            else:
                st.success(f"Verdict: **{verdict}** (Confidence: {conf:.1f}% | {ms} ms)")
            st.json(data)
