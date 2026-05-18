import streamlit as st
import pandas as pd
import joblib

# Load trained artifacts
model = joblib.load("Decision_heart.pkl")
scaler = joblib.load("scaler.pkl")
columns = joblib.load("columns.pkl")

# Title
st.title("🫀 Heart Disease Prediction App By Pawan Singh Bhadouriya")
st.markdown("Enter patient details below 👇")

# ---------------- INPUTS ---------------- #

age = st.slider("Age (years)", 18, 100, 0)

gender = st.selectbox("Gender", ["Male", "Female"])
gender = 1 if gender == "Male" else 0

impulse = st.slider("Impulse (BPM)", 40, 135,0 )

pressure_high = st.slider("Pressure High (mmHg)", 98, 214,0 )

pressure_low = st.slider("Pressure Low (mmHg)", 46, 99, 0)

glucose = st.slider("Glucose (mg/dL)", 82, 321, 0)

kcm = st.slider("KCM (ng/mL or U/L)", 0.49, 300.0, 0)

troponin = st.slider("Troponin (ng/mL)", 0.003, 10.0, 1)

# ---------------- PREDICTION ---------------- #

if st.button("Predict"):

    # Create input dataframe
    input_data = pd.DataFrame([[
        age, gender, impulse, pressure_high,
        pressure_low, glucose, kcm, troponin
    ]], columns=columns)

    # Ensure correct column order
    input_data = input_data[columns]

    # Scaling
    input_scaled = scaler.transform(input_data)

    # Prediction
    prediction = model.predict(input_scaled)

    # Output
    if prediction[0] == 1:
        st.error("⚠️ Positive: Heart Disease Risk Detected")
    else:
        st.success("✅ Negative: No Heart Disease Risk")