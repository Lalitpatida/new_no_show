import streamlit as st
import pandas as pd
import pickle
from src.modeling import load_model_for_inference
from src.config import PLOTS_DIR
import os

st.set_page_config(page_title="No-Show Predictor", layout="centered")
st.title("🏥 Patient No-Show Prediction")
st.markdown("### Enter patient appointment details to predict No-Show probability")

# Sidebar - Model Selection
st.sidebar.header("Model Settings")
balancing_mode = st.sidebar.selectbox(
    "Select Trained Model",
    options=["none", "upsample", "smote"],
    format_func=lambda x: {"none": "Original (Imbalanced)", 
                           "upsample": "Upsampled", 
                           "smote": "SMOTE Balanced"}[x]
)

# Load model
try:
    model, required_features = load_model_for_inference(balancing_mode)
    st.sidebar.success(f"Loaded {balancing_mode.upper()} model")
except FileNotFoundError:
    st.error(f"Model for '{balancing_mode}' not found. Please run main.py first with that mode.")
    st.stop()

# Input Form
with st.form("prediction_form"):
    col1, col2 = st.columns(2)
    
    with col1:
        age = st.number_input("Age", min_value=0, max_value=120, value=35)
        gender = st.selectbox("Gender", ["M", "F"])
        neighbourhood = st.text_input("Neighbourhood", "JARDIM DA PENHA")
        days_till_appointment = st.number_input("Days Till Appointment", min_value=0, value=7)
    
    with col2:
        hypertension = st.checkbox("Hypertension", value=False)
        diabetes = st.checkbox("Diabetes", value=False)
        alcoholism = st.checkbox("Alcoholism", value=False)
        sms_received = st.checkbox("SMS Received", value=False)
        handicap = st.number_input("Handicap Level (0-4)", min_value=0, max_value=4, value=0)
    
    submitted = st.form_submit_button("Predict No-Show")
    
    if submitted:
        # Create input DataFrame
        input_data = pd.DataFrame({
            'AGE': [age],
            'GENDER': [1 if gender == 'M' else 0],
            'NEIGHBOURHOOD': [neighbourhood.upper()],
            'DAYS_TILL_APPOINTMENT': [days_till_appointment],
            'HYPERTENSION': [int(hypertension)],
            'DIABETES': [int(diabetes)],
            'ALCOHOLISM': [int(alcoholism)],
            'SMS_RECEIVED': [int(sms_received)],
            'HANDCAP': [handicap],   # Note: original dataset uses HANDCAP
        })
        
        # Add GENDER_AGE (simplified - using basic mapping)
        age_bucket = pd.cut([age], bins=[0,13,18,31,51, float('inf')], 
                           labels=['0-12','13-17','18-30','31-50','50+'], right=False)[0]
        gender_age = f"{gender}_{age_bucket}"
        
        # One-hot encode GENDER_AGE (add all possible columns as 0 except the matching one)
        gender_age_cols = [col for col in required_features if col.startswith('GENDER_AGE_')]
        for col in gender_age_cols:
            input_data[col] = 0
        matching_col = f'GENDER_AGE_{gender_age}'
        if matching_col in input_data.columns:
            input_data[matching_col] = 1
        
        # Keep only required features + handle missing ones
        for feat in required_features:
            if feat not in input_data.columns and feat != 'NO_SHOW':
                input_data[feat] = 0
        
        input_data = input_data[required_features]
        
        # Predict
        prob = model.predict_proba(input_data)[0][1]
        prediction = model.predict(input_data)[0]
        
        st.subheader("Prediction Result")
        if prediction == 1:
            st.error(f" HIGH RISK OF NO-SHOW ({prob:.1%} probability)")
        else:
            st.success(f" Likely to SHOW UP ({prob:.1%} no-show probability)")
        
        st.progress(prob)
        st.caption(f"No-Show Probability: {prob:.1%}")

# Footer
st.sidebar.markdown("---")
st.sidebar.info("Run `main.py` first to train the models.")