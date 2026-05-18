import streamlit as st
import pandas as pd
import joblib
import os

# ---------------- LOAD MODELS (SAFE PATH) ---------------- #
model = joblib.load(os.path.join(os.path.dirname(__file__), "Decision_heart.pkl"))
scaler = joblib.load(os.path.join(os.path.dirname(__file__), "scaler.pkl"))
columns = joblib.load(os.path.join(os.path.dirname(__file__), "columns.pkl"))

# ---------------- TITLE ---------------- #
st.title("🫀 Heart Disease Prediction App By Pawan Singh Bhadouriya")
st.markdown("Enter patient details below 👇")

# ---------------- INPUTS ---------------- #

age = st.slider("Age (years)", 18, 100, 25)

gender = st.selectbox("Gender", ["Male", "Female"])
gender = 1 if gender == "Male" else 0

impulse = st.slider("Impulse (BPM)", 40, 135, 70)

pressure_high = st.slider("Pressure High (mmHg)", 98, 214, 120)

pressure_low = st.slider("Pressure Low (mmHg)", 46, 99, 80)

glucose = st.slider("Glucose (mg/dL)", 82, 321, 100)

kcm = st.slider("KCM (ng/mL or U/L)", 0.49, 300.0, 1.0)

troponin = st.slider("Troponin (ng/mL)", 0.003, 10.0, 0.01)

# ---------------- PREDICTION ---------------- #

if st.button("Predict"):

    # Create dataframe
    input_data = pd.DataFrame([[age, gender, impulse, pressure_high,
                                pressure_low, glucose, kcm, troponin]],
                               columns=columns)

    # Ensure order match
    input_data = input_data[columns]

    # Scale input
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)

    # Output
    if prediction[0] == 1:
        st.error("⚠️ Positive: Heart Disease Risk Detected")
    else:
        st.success("✅ Negative: No Heart Disease Risk")
