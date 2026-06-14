
# app.py — Customer CLV Prediction App
# Run with: streamlit run app.py

import streamlit as st
import pandas as pd
import numpy as np
import pickle

# Page config
st.set_page_config(
    page_title="Customer CLV Predictor",
    page_icon="🛒",
    layout="wide"
)

# Load saved model
@st.cache_resource
def load_model():
    model     = pickle.load(open("best_model_rf.pkl", "rb"))
    scaler    = pickle.load(open("scaler.pkl",        "rb"))
    label_map = pickle.load(open("label_map.pkl",     "rb"))
    return model, scaler, label_map

model, scaler, label_map = load_model()

# Title
st.title("🛒 Customer Lifetime Value Predictor")
st.subheader("RFM-Based Customer Segmentation")
st.markdown("Predict customer segment based on Recency, Frequency & Monetary values")

st.sidebar.header("Enter Customer Details")
recency   = st.sidebar.slider("Recency (days since last purchase)", 1, 365, 30)
frequency = st.sidebar.slider("Frequency (number of purchases)",    1, 100, 10)
monetary  = st.sidebar.slider("Monetary (total spent £)",           10, 50000, 500)
rfm_score = recency + frequency

if st.sidebar.button("🎯 Predict Segment", use_container_width=True):
    features = np.array([[recency, frequency, monetary, rfm_score]])
    scaled   = scaler.transform(features)
    cluster  = model.predict(scaled)[0]
    segment  = label_map.get(cluster, "Unknown")

    color_map = {
        0: "#f1c40f", 1: "#95a5a6",
        2: "#cd7f32", 3: "#e74c3c"
    }
    advice_map = {
        "Champions":          "Offer VIP rewards and personalized recommendations!",
        "Loyal":              "Upsell premium products and enroll in loyalty program!",
        "At Risk":            "Send win-back campaign with special discount!",
        "Lost":               "Last chance re-engagement with big discount!"
    }

    st.success(f"**Predicted Segment: {segment}**")
    col1, col2, col3 = st.columns(3)
    col1.metric("Recency",   f"{recency} days")
    col2.metric("Frequency", f"{frequency} purchases")
    col3.metric("Monetary",  f"£{monetary:,}")

    for key, advice in advice_map.items():
        if key in segment:
            st.info(f"💡 Recommendation: {advice}")
            break

st.markdown("---")
st.markdown("**Project:** Customer Lifetime Value Prediction | **Dataset:** Online Retail II (UCI)")
