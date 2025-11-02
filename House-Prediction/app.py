import streamlit as st
import pandas as pd
import joblib
from pathlib import Path
import sys

# -------------------------------
# Page setup
# -------------------------------
st.set_page_config(page_title="House Price Predictor", layout="centered")
st.title("House Price Predictor")
st.markdown("Use this app to estimate house prices based on property features.")

# -------------------------------
# Load model and preprocessor
# -------------------------------
MODEL_DIR = Path(__file__).resolve().parent / "models"

model_path = MODEL_DIR / "rf_model.joblib"

if not model_path.exists():
    st.error(f"Model file not found at: {model_path}. Please train the model first.")
    st.stop()

bundle = joblib.load(model_path)
model = bundle["model"]
preprocessor = bundle["preprocessor"]

# -------------------------------
# Sidebar input section
# -------------------------------
st.sidebar.header("Enter House Details")

GrLivArea = st.sidebar.number_input("Above ground living area (sq ft)", min_value=200, max_value=10000, value=1500)
OverallQual = st.sidebar.slider("Overall Quality (1–10)", 1, 10, 6)
TotalBsmtSF = st.sidebar.number_input("Basement area (sq ft)", 0, 5000, 800)
FullBath = st.sidebar.slider("Full bathrooms", 0, 4, 2)
BedroomAbvGr = st.sidebar.slider("Bedrooms above ground", 0, 10, 3)

# -------------------------------
# Create input DataFrame
# -------------------------------
input_df = pd.DataFrame([{
    "Id": 0,
    "GrLivArea": GrLivArea,
    "OverallQual": OverallQual,
    "TotalBsmtSF": TotalBsmtSF,
    "FullBath": FullBath,
    "BedroomAbvGr": BedroomAbvGr,
}])

# Fill missing columns with defaults
expected_columns = preprocessor.feature_names_in_
for col in expected_columns:
    if col not in input_df.columns:
        # Assign numeric 0 or string "None" depending on column type
        try:
            input_df[col] = 0
        except Exception:
            input_df[col] = "None"

# -------------------------------
# Prediction
# -------------------------------
if st.button("Predict"):
    try:
        X = input_df.drop(columns=["Id"], errors="ignore")
        X_transformed = preprocessor.transform(X)
        pred = model.predict(X_transformed)

        st.success(f"Predicted Sale Price: ${pred[0]:,.2f}")

    except Exception as e:
        st.error(f"Error during prediction: {e}")

# -------------------------------
# Footer
# -------------------------------
st.markdown("---")
st.caption("Developed using Streamlit and scikit-learn.")
