import pickle
import streamlit as st
import pandas as pd
import numpy as np

# ---------------------------------------------------
# Page Config
# ---------------------------------------------------
st.set_page_config(page_title="Heart Risk Classifier", page_icon="❤️")

st.title("❤️ Heart Attack Risk Classification App")
st.markdown("Fill in the patient details below and click **Predict Risk**.")

# ---------------------------------------------------
# Load Model
# ---------------------------------------------------
try:
    with open("rf_model.pkl", "rb") as file:
        model = pickle.load(file)
    st.success("✅ Model loaded successfully")
except FileNotFoundError:
    st.error("❌ rf_model.pkl file not found in project folder.")
    st.stop()
except Exception as e:
    st.error(f"❌ Model loading failed: {e}")
    st.stop()

# ---------------------------------------------------
# Input Fields
# ---------------------------------------------------
st.subheader("🩺 Patient Information")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age", min_value=20, max_value=100, value=25)
    restingbp = st.number_input("RestingBP", min_value=0, max_value=300, value=120)
    cholesterol = st.number_input("Cholesterol", min_value=0, max_value=600, value=180)
    fastingbs = st.selectbox("FastingBS (1 = >120 sugar)", (0, 1))
    maxhr = st.number_input("MaxHR", min_value=60, max_value=250, value=140)
    oldpeak = st.number_input("Oldpeak", min_value=-3.0, max_value=6.5, value=1.0, step=0.1)

with col2:
    gender = st.selectbox("Gender", ("M", "F"))
    chestpaintype = st.selectbox("ChestPainType", ("ATA", "NAP", "ASY", "TA"))
    restingecg = st.selectbox("RestingECG", ("Normal", "ST", "LVH"))
    exerciseangina = st.selectbox("ExerciseAngina", ("N", "Y"))
    st_slope = st.selectbox("ST_Slope", ("Up", "Flat", "Down"))

# ---------------------------------------------------
# Convert Inputs to Model Features
# ---------------------------------------------------
input_features = pd.DataFrame({
    "Age": [age],
    "RestingBP": [restingbp],
    "Cholesterol": [cholesterol],
    "FastingBS": [fastingbs],
    "MaxHR": [maxhr],
    "Oldpeak": [oldpeak],

    "sex": [1 if gender == "M" else 0],
    "exerciseAngina": [1 if exerciseangina == "Y" else 0],

    "RestingECG_LVH": [1 if restingecg == "LVH" else 0],
    "RestingECG_Normal": [1 if restingecg == "Normal" else 0],
    "RestingECG_ST": [1 if restingecg == "ST" else 0],

    "ChestPainType_ASY": [1 if chestpaintype == "ASY" else 0],
    "ChestPainType_ATA": [1 if chestpaintype == "ATA" else 0],
    "ChestPainType_NAP": [1 if chestpaintype == "NAP" else 0],
    "ChestPainType_TA": [1 if chestpaintype == "TA" else 0],

    "st_Slope": [{"Up": 0, "Down": 1, "Flat": 2}[st_slope]]
})

# ---------------------------------------------------
# Show Input Summary
# ---------------------------------------------------
st.subheader("📋 Input Summary")
st.dataframe(input_features)

# ---------------------------------------------------
# Prediction
# ---------------------------------------------------
if st.button("🔍 Predict Risk"):
    try:
        prediction = model.predict(input_features)[0]

        if hasattr(model, "predict_proba"):
            probability = model.predict_proba(input_features)[0]
        else:
            probability = None

        st.markdown("---")

        if prediction == 1:
            if probability is not None:
                st.error(f"🚨 Heart Attack Risk: HIGH ({probability[1]*100:.1f}% confidence)")
            else:
                st.error("🚨 Heart Attack Risk: HIGH")
        else:
            if probability is not None:
                st.success(f"✅ Heart Attack Risk: LOW ({probability[0]*100:.1f}% confidence)")
            else:
                st.success("✅ Heart Attack Risk: LOW")

    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")