import streamlit as st
import numpy as np
import joblib

st.set_page_config(page_title="Titanic Survival Prediction", page_icon="🚢")

st.title("🚢 Titanic Survival Prediction App")

# ===============================
# Load Model & Preprocessors
# ===============================
try:
    model = joblib.load("titanic_model.joblib")
    scaler = joblib.load("scaler.joblib")
    gender_encoder = joblib.load("gender_encoder.joblib")
    embarked_encoder = joblib.load("embarked_encoder.joblib")
except FileNotFoundError:
    st.error(
        "❌ Model files not found.\n\n"
        "Please make sure the following files exist in the root directory:\n"
        "- titanic_model.joblib\n"
        "- scaler.joblib\n"
        "- gender_encoder.joblib\n"
        "- embarked_encoder.joblib"
    )
    st.stop()

# ===============================
# User Inputs
# ===============================
pclass_options = {1: "1st Class", 2: "2nd Class", 3: "3rd Class"}
pclass = st.selectbox(
    "Passenger Class",
    options=list(pclass_options.keys()),
    format_func=lambda x: pclass_options[x]
)

gender = st.selectbox("Gender", ["male", "female"])

age = st.slider("Age", 0.0, 100.0, 30.0, step=0.5)
family = st.slider(
    "Number of Family Members (Siblings / Spouses / Parents / Children)",
    0, 10, 0
)
fare = st.number_input("Fare Paid ($)", min_value=0.0, value=30.0)

embarked = st.selectbox("Port of Embarkation", ["S", "C", "Q"])

# ===============================
# Encode & Scale Input
# ===============================
gender_encoded = gender_encoder.transform([gender])[0]
embarked_encoded = embarked_encoder.transform([embarked])[0]

input_data = np.array([
    [pclass, gender_encoded, age, family, fare, embarked_encoded]
])

input_scaled = scaler.transform(input_data)

# ===============================
# Prediction
# ===============================
if st.button("Predict Survival"):
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    if prediction == 1:
        st.success(
            f"🎉 Passenger SURVIVED!\n\n"
            f"🔢 Survival Probability: **{probability:.2f}**"
        )
        st.balloons()
    else:
        st.error(
            f"💀 Passenger DID NOT SURVIVE.\n\n"
            f"🔢 Survival Probability: **{probability:.2f}**"
        )
