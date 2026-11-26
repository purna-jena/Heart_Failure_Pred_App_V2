import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load the trained model and scaler
model = joblib.load('heart_failure_model_v2.pkl')
scaler = joblib.load('heart_failure_scaler_v2.pkl')

st.title("Heart Failure Prediction App")

age = st.slider("Age", min_value=0, max_value=100, value=50)
anaemia = st.selectbox("Anemia (0: No, 1: Yes)", [0, 1])
creatinine_phosphokinase = st.number_input("Creatinine Phosphokinase (mcg/L)", min_value=0, value=8000)
diabetes = st.selectbox("Diabetes (0: No, 1: Yes)", [0, 1])
ejection_fraction = st.slider("Ejection Fraction (%)", min_value=0, max_value=100, value=50)
high_blood_pressure = st.radio("High Blood Pressure (0: No, 1: Yes)", [0, 1])
platelets = st.number_input("Platelets (kiloplatelets/mL)", min_value=0, value=250000)
serum_creatinine = st.number_input("Serum Creatinine (mg/dL)", min_value=0.0, value=1.0)
serum_sodium = st.number_input("Serum Sodium (mEq/L)", min_value=0, value=135)
sex = st.radio("Sex (0: Female, 1: Male)", [0, 1])
smoking = st.radio("Smoking (0: No, 1: Yes)", [0, 1])
time = st.number_input("Time (days)", min_value=0, value=100)

if st.button("Predict Heart Failure"):
    input_data = np.array([[age, anaemia, creatinine_phosphokinase, diabetes, ejection_fraction,
                            high_blood_pressure, platelets, serum_creatinine, serum_sodium,
                            sex, smoking, time]])
    
    # Scale the input data
    input_data_scaled = scaler.transform(input_data)
    
    # Make prediction
    prediction = model.predict(input_data_scaled)
    
    if prediction[0] == 1:
        st.error("The patient is at risk of heart failure.")
    else:
        st.success("The patient is not at risk of heart failure.")
