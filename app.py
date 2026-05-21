import streamlit as st
import pandas as pd
import numpy as np
import joblib
import shap
import matplotlib.pyplot as plt

# ── Page config MUST be first ─────────────────────────────
st.set_page_config(
    page_title="Diabetes Risk Predictor",
    page_icon="🩺",
    layout="centered"
)

# ── Hide default Streamlit menu and footer ────────────────
hide_style = """
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    </style>
"""
st.markdown(hide_style, unsafe_allow_html=True)

# ── Load saved model artifacts ────────────────────────────
@st.cache_resource
def load_artifacts():
    model  = joblib.load('diabetes_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return model, scaler

model, scaler = load_artifacts()

# ── App Header ────────────────────────────────────────────
st.title("🩺 Diabetes Risk Predictor")
st.markdown("""
This app predicts the likelihood of diabetes based on clinical measurements.
Fill in the patient details below and click **Predict**.

> ⚠️ This tool is for educational purposes only and is not medical advice.
""")

# ── Sidebar Inputs ────────────────────────────────────────
st.sidebar.header("Patient Information")

pregnancies = st.sidebar.number_input(
    "Pregnancies", min_value=0, max_value=20, value=1,
    help="Number of times pregnant"
)
glucose = st.sidebar.slider(
    "Glucose Level (mg/dL)", min_value=50, max_value=250, value=120,
    help="Plasma glucose concentration"
)
blood_pressure = st.sidebar.slider(
    "Blood Pressure (mmHg)", min_value=30, max_value=130, value=70,
    help="Diastolic blood pressure"
)
skin_thickness = st.sidebar.slider(
    "Skin Thickness (mm)", min_value=5, max_value=100, value=20,
    help="Triceps skin fold thickness"
)
insulin = st.sidebar.slider(
    "Insulin (IU/mL)", min_value=0, max_value=900, value=80,
    help="2-hour serum insulin"
)
bmi = st.sidebar.slider(
    "BMI", min_value=10.0, max_value=70.0, value=25.0, step=0.1,
    help="Body mass index"
)
dpf = st.sidebar.slider(
    "Diabetes Pedigree Function", min_value=0.0, max_value=3.0,
    value=0.5, step=0.01,
    help="Genetic diabetes risk score"
)
age = st.sidebar.slider(
    "Age", min_value=18, max_value=100, value=30,
    help="Patient age in years"
)

# ── Predict Button ────────────────────────────────────────
if st.sidebar.button("🔍 Predict", use_container_width=True):

    # Build input dataframe
    input_data = pd.DataFrame([{
        'Pregnancies':              pregnancies,
        'Glucose':                  glucose,
        'BloodPressure':            blood_pressure,
        'SkinThickness':            skin_thickness,
        'Insulin':                  insulin,
        'BMI':                      bmi,
        'DiabetesPedigreeFunction': dpf,
        'Age':                      age
    }])

    # ── Preprocess — replace zeros with training medians ──
    medians = {
        'Glucose':       117.0,   # ← paste your actual values here
        'BloodPressure': 72.0,
        'SkinThickness': 23.0,
        'Insulin':       125.0,
        'BMI':           32.0
    }

    for col, median_val in medians.items():
        if input_data[col].values[0] == 0:
            input_data[col] = median_val

    input_scaled = scaler.transform(input_data)

    # ── Predict ───────────────────────────────────────────
    prediction  = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0][1]

    # ── Result Display ────────────────────────────────────
    st.markdown("---")
    st.subheader("Prediction Result")

    col1, col2 = st.columns(2)

    with col1:
        if prediction == 1:
            st.error("⚠️ High Diabetes Risk")
        else:
            st.success("✅ Low Diabetes Risk")

    with col2:
        st.metric(
            label="Probability of Diabetes",
            value=f"{probability * 100:.1f}%"
        )

    # ── Risk Gauge ────────────────────────────────────────
    st.markdown("---")
    st.subheader("Risk Level")

    if probability < 0.3:
        risk_label = "🟢 Low Risk"
    elif probability < 0.6:
        risk_label = "🟡 Moderate Risk"
    else:
        risk_label = "🔴 High Risk"

    st.markdown(f"### {risk_label}")
    st.progress(float(probability))

    # ── SHAP Explanation ──────────────────────────────────
    st.markdown("---")
    st.subheader("Why this prediction?")
    st.markdown("The chart below shows which factors drove this result.")

    explainer   = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(input_scaled)

    fig, ax = plt.subplots(figsize=(8, 4))
    shap.bar_plot(
        shap_values[0],
        feature_names=input_data.columns.tolist(),
        max_display=8,
        show=False
    )
    plt.tight_layout()
    st.pyplot(fig)

    # ── Input Summary ─────────────────────────────────────
    st.markdown("---")
    st.subheader("Patient Summary")
    st.dataframe(input_data.T.rename(columns={0: "Value"}))

# ── Footer ────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "Built with ❤️ using Streamlit · "
    "Model: XGBoost · "
    "Dataset: Pima Indians Diabetes Database"
)