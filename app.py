import streamlit as st
import pandas as pd
import joblib

model = joblib.load('SVM_HD.pkl')
scaler = joblib.load('Scaler.pkl')
expected_columns = joblib.load('columns.pkl')


st.title("Heart Disease Prediction")
st.markdown("provide the following details to predict the likelihood of heart disease:")
age = st.slider("Age", 18, 100, 40)
sex = st.selectbox("Sex", ["Male", "Female"])
chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "ASY", "TA"])
resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", 80, 200, 120)
cholesterol = st.number_input("Cholesterol (mg/dl)", 100, 400, 200)
Fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
max_hr = st.number_input("Maximum Heart Rate Achieved", 60, 220, 150)
exercise_angina = st.selectbox("Exercise Induced Angina", [0, 1])
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

if st.button("Predict"):
    input_data = pd.DataFrame({
        "age": [age],
        "sex": [sex],
        "chest_pain": [chest_pain],
        "resting_bp": [resting_bp],
        "cholesterol": [cholesterol],
        "Fasting_bs": [Fasting_bs],
        "resting_ecg": [resting_ecg],
        "max_hr": [max_hr],
        "exercise_angina": [exercise_angina],
        "st_slope": [st_slope]
    })

    input_df = input_data

    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    
    input_df = input_df[expected_columns]

    scaled_input = scaler.transform(input_df)
    prediction = model.predict(scaled_input)[0]

    if prediction == 1:
        st.error("The model predicts that you are likely to have heart disease. Please consult a healthcare professional for further evaluation.")
    else:   
        st.success("The model predicts that you are unlikely to have heart disease. However, please consult a healthcare professional for a comprehensive assessment.")