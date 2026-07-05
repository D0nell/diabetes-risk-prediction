"""
streamlit_app.py
-----------------
OPTIONAL deployment: a simple web app where a user enters patient
measurements and gets a diabetes risk prediction from the trained
ensemble model.

Run 02_train_model.py first, then launch this with:
    streamlit run app/streamlit_app.py
"""

import streamlit as st
import joblib
import numpy as np
import os

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

models = joblib.load(os.path.join(MODELS_DIR, "models.pkl"))
scaler = joblib.load(os.path.join(MODELS_DIR, "scaler.pkl"))
feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))
ensemble = models["Ensemble (Voting)"]

st.title("🩺 Diabetes Risk Predictor")
st.write("Enter patient details below. Predictions are made by a soft-voting "
         "ensemble of Logistic Regression, Random Forest, and KNN.")

st.sidebar.header("Patient Measurements")
inputs = {}
inputs["Pregnancies"] = st.sidebar.number_input("Pregnancies", 0, 20, 1)
inputs["Glucose"] = st.sidebar.number_input("Glucose", 0, 300, 120)
inputs["BloodPressure"] = st.sidebar.number_input("Blood Pressure", 0, 200, 70)
inputs["SkinThickness"] = st.sidebar.number_input("Skin Thickness", 0, 100, 20)
inputs["Insulin"] = st.sidebar.number_input("Insulin", 0, 900, 80)
inputs["BMI"] = st.sidebar.number_input("BMI", 0.0, 70.0, 25.0)
inputs["DiabetesPedigreeFunction"] = st.sidebar.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
inputs["Age"] = st.sidebar.number_input("Age", 1, 120, 30)

if st.sidebar.button("Predict"):
    X_input = np.array([[inputs[f] for f in feature_names]])
    X_scaled = scaler.transform(X_input)

    prediction = ensemble.predict(X_scaled)[0]
    probability = ensemble.predict_proba(X_scaled)[0][1]

    st.subheader("Result")
    if prediction == 1:
        st.error(f"⚠️ High risk of diabetes (probability: {probability:.1%})")
    else:
        st.success(f"✅ Low risk of diabetes (probability: {probability:.1%})")

    st.caption("This is a student ML project for demonstration purposes only, "
               "and is not a substitute for medical advice.")
