import streamlit as st
import pandas as pd
import joblib

model = joblib.load('KNN_heart.pkl')
scaler = joblib.load('scaler.pkl')
expected_columns = joblib.load('columns.pkl')


st.title("Heart Stroke Prediction By Amol !!!")
st.markdown("Provide the following details to predict the heart disease risk.")

age = st.number_input("Age", min_value=0, max_value=120, value=50)
sex = st.selectbox("SEX", ["Male", "Female"])
chest_pain = st.selectbox("Chest pain Type", ["ATA", "NAP", "ASY", "TA","ASY"])
resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=200, value=120)
cholesterol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["Yes", "No"])
resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST-T Abnormality", "Left Ventricular Hypertrophy"])
max_hr = st.slider("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
exercise_angina = st.selectbox("Exercise Induced Angina", ["Yes", "No"])
oldpeak = st.number_input("Oldpeak (ST depression induced by exercise)", min_value=0.0, max_value=10.0, value=1.0)
st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])


if st.button("Predict"):
    raw_input = {
        'Age': age,
        'Resting_bp': resting_bp,
        'Cholesterol': cholesterol,
        'fasting_bs': fasting_bs,
        'max_hr': max_hr,
        'oldpeak': oldpeak,
        'sex_'+ sex:1,
        'chest_pain_' + chest_pain:1,
        'Resting_ECG_' + resting_ecg:1,
        'ExerciseAngina_' + exercise_angina:1,
        'St_Slope_ ' + st_slope :1
        
    }

    input_df = pd.DataFrame([raw_input])
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    
    input_df = input_df[expected_columns]
    input_df_scaled = scaler.transform(input_df)

    prediction = model.predict(input_df_scaled)[0]
    if prediction == 1:
        st.error("The model predicts that you are at risk of heart disease. Please consult a healthcare professional.")
    else:
        st.success("The model predicts that you are not at risk of heart disease. Keep maintaining a healthy lifestyle!")