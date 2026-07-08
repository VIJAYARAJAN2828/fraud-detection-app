import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(page_title="Healthcare Provider Fraud Detection", layout="wide")

# Resolve model path relative to this script's location (works regardless of run directory)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "..", "model", "fraud_model.pkl")
FEATURES_PATH = os.path.join(BASE_DIR, "..", "model", "feature_columns.pkl")

model = joblib.load(MODEL_PATH)
feature_cols = joblib.load(FEATURES_PATH)

st.title("🏥 Healthcare Provider Fraud Detection")
st.write("Upload provider-level claim features to predict fraud risk.")

uploaded_file = st.file_uploader("Upload CSV (provider-level features)", type=["csv"])

if uploaded_file is not None:
    input_df = pd.read_csv(uploaded_file)

    missing_cols = set(feature_cols) - set(input_df.columns)
    if missing_cols:
        st.error(f"Missing required columns: {missing_cols}")
    else:
        X = input_df[feature_cols]

        proba = model.predict_proba(X)[:, 1]
        threshold = st.slider("Fraud probability threshold", 0.0, 1.0, 0.68, 0.01)
        prediction = (proba >= threshold).astype(int)

        results = input_df.copy()
        results["Fraud_Probability"] = proba
        results["Predicted_Fraud"] = prediction

        st.subheader("Results")
        st.dataframe(
            results.sort_values("Fraud_Probability", ascending=False),
            use_container_width=True
        )

        st.subheader("Summary")
        col1, col2 = st.columns(2)
        col1.metric("Providers Flagged", int(prediction.sum()))
        col2.metric("Total Providers", len(results))

        csv = results.to_csv(index=False).encode("utf-8")
        st.download_button("Download Results", csv, "fraud_predictions.csv", "text/csv")
else:
    st.info("Upload a CSV with the same provider-level features used in training.")