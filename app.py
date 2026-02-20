import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from io import BytesIO

# -------------------------------
# ✅ Page settings
# -------------------------------
st.set_page_config(
    page_title="Movie Review Sentiment - AdaBoost",
    page_icon="🎬",
    layout="wide",
)

st.markdown("""
<style>
.main {
    background-color: #F8F9FA;
}
.stButton>button {
    width: 100%;
    border-radius: 8px;
    font-size: 16px;
}
textarea {
    border-radius: 10px;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------
# ✅ Load Model
# -------------------------------
@st.cache_resource
def load_model():
    return joblib.load("ada_sentiment_model.joblib")

model = load_model()

# -------------------------------
# ✅ Clean Text Function
# -------------------------------
def clean_text(s):
    s = re.sub(r"<.*?>", " ", s)
    s = re.sub(r"http\S+|www.\S+", " ", s)
    s = re.sub(r"[^a-zA-Z0-9\s']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s.lower()

# -------------------------------
# ✅ UI HEADER
# -------------------------------
st.title("🎬 Movie Review Sentiment Analysis")
st.subheader("Powered by AdaBoost + TF-IDF")

st.markdown("""
This app predicts whether a movie review is **Positive** or **Negative**  
based on a trained AdaBoost classifier with TF-IDF features.
""")

st.divider()

# -------------------------------
# ✅ Layout columns
# -------------------------------
col1, col2 = st.columns([1.2, 1])

# -------------------------------
# ✅ LEFT SECTION (INPUT + PREDICTION)
# -------------------------------
with col1:
    st.header("💬 Enter Movie Review")

    review_text = st.text_area("Type or paste a movie review:", height=230)

    sample_col1, sample_col2, sample_col3 = st.columns(3)
    with sample_col1:
        if st.button("Sample Positive"):
            review_text = "A beautifully directed film with amazing acting. The story kept me hooked."

    with sample_col2:
        if st.button("Sample Negative"):
            review_text = "The movie was boring and too long. Terrible acting and predictable plot."

    with sample_col3:
        if st.button("Mixed Review"):
            review_text = "Some scenes were good but overall the movie felt slow and poorly executed."

    if st.button("🔍 Predict Sentiment"):
        if review_text.strip() == "":
            st.warning("Please enter a review first.")
        else:
            cleaned = clean_text(review_text)
            pred = model.predict([cleaned])[0]
            proba = model.predict_proba([cleaned])[0]

            sentiment = "✅ Positive" if pred == 1 else "❌ Negative"
            color = "green" if pred == 1 else "red"

            st.markdown(f"### Prediction: <span style='color:{color};'>{sentiment}</span>", unsafe_allow_html=True)

            st.progress(int(np.max(proba)*100))

            st.write("#### Probability Scores")
            st.json({
                "Negative": float(proba[0]),
                "Positive": float(proba[1])
            })

            # ✅ Wordcloud
            st.write("#### WordCloud of Input Review")
            wc = WordCloud(width=700, height=350, background_color="white").generate(cleaned)
            st.image(wc.to_array(), use_column_width=True)

st.divider()

# -------------------------------
# ✅ RIGHT SECTION: Model Summary
# -------------------------------
with col2:
    st.header("📊 Model Information")
    st.info("""
**Model:** AdaBoostClassifier  
**Features:** TF-IDF (1–2 ngrams), 20k max features  
**Training Samples:** 35,000  
**Accuracy:** ~82-85%  
**AUC:** ~0.91
""")

    # st.write("✅ Fast inference\n✅ Optimized for Streamlit\n✅ No training required inside app\n✅ Lightweight & deployable")

    st.header("📂 Files Used")
    st.code("ada_sentiment_model.joblib")
    st.code("app.py")

st.markdown("---")
st.caption("Developed with ❤️ using AdaBoost, TF-IDF, and Streamlit.")
