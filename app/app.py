
import streamlit as st
import pandas as pd
import joblib
import os
from datetime import datetime
from scipy.sparse import hstack, csr_matrix
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="GitHub Issue Intelligence",
    page_icon="🐙",
    layout="centered"
)

# Custom styling
st.markdown("""
<style>
    .block-container {
        max-width: 850px;
        padding-top: 2.5rem;
    }

    .hero {
        padding: 25px;
        border-radius: 15px;
        background: linear-gradient(120deg, #172554, #312e81);
        color: white;
        margin-bottom: 25px;
    }

    .hero h1 {
        color: white;
        margin-bottom: 8px;
    }

    .hero p {
        color: #dbeafe;
        margin-bottom: 0;
    }

    div.stButton > button {
        width: 100%;
        border-radius: 8px;
        height: 48px;
        font-weight: 600;
    }

    .result-label {
        font-size: 14px;
        color: gray;
    }
</style>
""", unsafe_allow_html=True)

# Load model
ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "issue_classifier.pkl"

if not MODEL_PATH.exists():
    st.error("Model file not found. Check models/issue_classifier.pkl")
    st.stop()

bundle = joblib.load(MODEL_PATH)

model = bundle["model"]
tfidf = bundle["tfidf"]
scaler = bundle["scaler"]
features = bundle["features"]
threshold = bundle["threshold"]

# Header
st.markdown("""
<div class="hero">
    <h1>🐙 GitHub Issue resolution </h1>
    <p>AI-powered prediction of GitHub issue resolution time.</p>
</div>
""", unsafe_allow_html=True)

st.markdown("### Analyze an issue")
st.write(
    "Enter an issue's title and description to estimate "
    "whether it will be closed within 7 days."
)

# Input section
with st.container(border=True):
    title = st.text_input(
        "Issue title",
        placeholder="e.g. API returns 500 Internal Server Error"
    )

    body = st.text_area(
        "Issue description",
        placeholder="Describe the issue, expected behavior, actual behavior...",
        height=180
    )

    predict = st.button("🔍 Predict Resolution", type="primary")

# Prediction
if predict:

    if not title.strip():
        st.warning("Please enter an issue title.")

    else:
        now = datetime.now()

        structured_data = {
            "created_day": now.weekday(),
            "created_hour": now.hour,
            "created_month": now.month,
            "title_length": len(title),
            "body_length": len(body),
            "word_count": len((title + " " + body).split()),
            "is_weekend": int(now.weekday() >= 5)
        }

        structured_df = pd.DataFrame(
            [structured_data],
            columns=features
        )

        issue_text = title + " " + body

        text_features = tfidf.transform([issue_text])
        numeric_features = scaler.transform(structured_df)

        combined_features = hstack([
            text_features,
            csr_matrix(numeric_features)
        ])

        score = model.predict_proba(combined_features)[0, 1]

        st.divider()
        st.markdown("### Prediction result")

        col1, col2 = st.columns(2)

        with col1:
            st.metric("Model score", f"{score * 100:.2f}%")

        with col2:
            st.metric("Decision threshold", f"{threshold * 100:.0f}%")

        st.progress(float(score))

        if score >= threshold:
            st.success("✅ Likely to be closed within 7 days.")
        else:
            st.warning("⏳ Unlikely to be closed within 7 days.")

        st.caption(
            "This is a model score, not a calibrated probability. "
            "Predictions are estimates, not guarantees."
        )

# Footer
st.divider()

st.caption(
    "GitHub Issue Intelligence | Machine Learning Project | "
    "Built with Python, Scikit-learn and Streamlit"
)
