import streamlit as st
import pandas as pd
import joblib

# ---------------------- PAGE CONFIG ----------------------
st.set_page_config(
    page_title="Heart Stroke Prediction By Amol Nagrale",
    page_icon="❤️",
    layout="centered",
    initial_sidebar_state="expanded"
)

# ---------------------- CUSTOM CSS ----------------------
st.markdown("""
    <style>
    .main {
        background-color: #fff5f5;
    }
    .stApp {
        background: linear-gradient(135deg, #fff5f5 0%, #ffe8e8 100%);
    }
    h1 {
        color: #c0392b;
        text-align: center;
        font-weight: 800;
        padding-bottom: 0px;
    }
    .subtitle {
        text-align: center;
        color: #7f8c8d;
        font-size: 16px;
        margin-bottom: 25px;
    }
    div.stButton > button {
        background: linear-gradient(90deg, #e74c3c, #c0392b);
        color: white;
        font-weight: bold;
        font-size: 18px;
        border-radius: 12px;
        padding: 10px 24px;
        border: none;
        width: 100%;
        transition: 0.3s;
    }
    div.stButton > button:hover {
        background: linear-gradient(90deg, #c0392b, #922b21);
        transform: scale(1.02);
    }
    .section-card {
        background-color: white;
        border-radius: 15px;
        padding: 20px;
        margin-bottom: 15px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.06);
    }
    .footer {
        text-align: center;
        color: #95a5a6;
        font-size: 13px;
        margin-top: 30px;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------- LOAD MODEL ----------------------
model = joblib.load('KNN_heart.pkl')
scaler = joblib.load('scaler.pkl')
expected_columns = joblib.load('columns.pkl')

# ---------------------- SIDEBAR ----------------------
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2382/2382533.png", width=100)
    st.markdown("## About")
    st.info(
        "This app uses a **K-Nearest Neighbors (KNN)** model trained on "
        "clinical data to estimate the risk of heart disease.\n\n"
        "⚠️ This tool is for educational purposes only and is **not** a "
        "substitute for professional medical advice."
    )
    st.markdown("---")
    st.markdown("Made with ❤️ by **Amol Nagrale**")

# ---------------------- HEADER ----------------------
st.title("❤️ Heart Stroke Prediction")
st.markdown('<p class="subtitle">Fill in the details below to assess your heart disease risk</p>', unsafe_allow_html=True)

# ---------------------- INPUT FORM ----------------------
st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("🧑 Personal Information")
col1, col2 = st.columns(2)
with col1:
    age = st.number_input("Age", min_value=0, max_value=120, value=50)
with col2:
    sex = st.selectbox("Sex", ["Male", "Female"])
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("🩺 Clinical Measurements")
col1, col2 = st.columns(2)
with col1:
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=80, max_value=200, value=120)
    cholesterol = st.number_input("Cholesterol (mg/dl)", min_value=100, max_value=600, value=200)
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", ["Yes", "No"])
with col2:
    resting_ecg = st.selectbox("Resting ECG", ["Normal", "ST-T Abnormality", "Left Ventricular Hypertrophy"])
    max_hr = st.slider("Max Heart Rate Achieved", min_value=60, max_value=220, value=150)
    oldpeak = st.number_input("Oldpeak (ST depression)", min_value=0.0, max_value=10.0, value=1.0)
st.markdown('</div>', unsafe_allow_html=True)

st.markdown('<div class="section-card">', unsafe_allow_html=True)
st.subheader("🏃 Exercise Related")
col1, col2 = st.columns(2)
with col1:
    chest_pain = st.selectbox("Chest Pain Type", ["ATA", "NAP", "ASY", "TA"])
    exercise_angina = st.selectbox("Exercise Induced Angina", ["Yes", "No"])
with col2:
    st_slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])
st.markdown('</div>', unsafe_allow_html=True)

# ---------------------- PREDICTION ----------------------
st.markdown("###")
if st.button("🔍 Predict Risk"):
    raw_input = {
        'Age': age,
        'RestingBP': resting_bp,
        'Cholesterol': cholesterol,
        'FastingBS': 1 if fasting_bs == "Yes" else 0,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angina: 1,
        'ST_Slope_' + st_slope: 1
    }

    input_df = pd.DataFrame([raw_input])
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[expected_columns]
    input_df_scaled = scaler.transform(input_df)

    prediction = model.predict(input_df_scaled)[0]

    st.markdown("---")
    if prediction == 1:
        st.error("⚠️ **High Risk Detected** — The model predicts you may be at risk of heart disease. Please consult a healthcare professional for further evaluation.")
    else:
        st.success("✅ **Low Risk Detected** — The model predicts you are not currently at risk. Keep maintaining a healthy lifestyle!")
    st.balloons() if prediction == 0 else None

st.markdown('<p class="footer">Built with Streamlit • For educational purposes only</p>', unsafe_allow_html=True)