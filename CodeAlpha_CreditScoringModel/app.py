import streamlit as st
import pandas as pd
import numpy as np
import joblib

# Load models and transformers
@st.cache_resource
def load_assets():
    model = joblib.load('best_model.pkl')
    scaler = joblib.load('scaler.pkl')
    encoders = joblib.load('label_encoders.pkl')
    features = joblib.load('model_features.pkl')
    return model, scaler, encoders, features

try:
    model, scaler, encoders, features = load_assets()
except Exception as e:
    st.error(f"Error loading models. Please ensure you have run the training pipeline first. {str(e)}")
    st.stop()

st.set_page_config(page_title="Credit Scoring System", page_icon="🏦", layout="wide")

st.title("🏦 Credit Scoring Prediction System")
st.markdown("### Evaluate customer creditworthiness based on their financial profile.")
st.markdown("---")

# Create layout columns
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Personal Details")
    age = st.number_input("Age", min_value=18, max_value=100, value=30)
    marital_status = st.selectbox("Marital Status", ['Single', 'Married', 'Divorced', 'Widowed'])
    education_level = st.selectbox("Education Level", ['High School', 'Bachelor', 'Master', 'PhD'])
    employment_status = st.selectbox("Employment Status", ['Employed', 'Unemployed', 'Self-Employed'])
    
with col2:
    st.subheader("💰 Financial Status")
    monthly_income = st.number_input("Monthly Income ($)", min_value=0, value=5000)
    savings_balance = st.number_input("Savings Balance ($)", min_value=0, value=15000)
    existing_debts = st.number_input("Existing Debts ($)", min_value=0, value=2000)
    num_credit_cards = st.number_input("Number of Credit Cards", min_value=0, max_value=20, value=2)

with col3:
    st.subheader("📊 Loan & Credit History")
    loan_amount = st.number_input("Loan Amount ($)", min_value=0, value=10000)
    loan_duration = st.selectbox("Loan Duration (Months)", [12, 24, 36, 48, 60])
    credit_history = st.selectbox("Credit History", ['Poor', 'Fair', 'Good', 'Excellent'])
    payment_history = st.slider("Payment History Score (0-100)", min_value=0, max_value=100, value=80)
    default_history = st.selectbox("Default History", ['Yes', 'No'])

st.markdown("---")
submit_button = st.button("🔍 Predict Creditworthiness", type="primary", use_container_width=True)

if submit_button:
    with st.spinner("Analyzing profile..."):
        # Prepare input data
        input_data = {
            'Age': age,
            'Monthly Income': monthly_income,
            'Employment Status': employment_status,
            'Loan Amount': loan_amount,
            'Credit History': credit_history,
            'Existing Debts': existing_debts,
            'Payment History': payment_history,
            'Number of Credit Cards': num_credit_cards,
            'Loan Duration': loan_duration,
            'Savings Balance': savings_balance,
            'Marital Status': marital_status,
            'Education Level': education_level,
            'Default History': default_history,
            'Annual Income': monthly_income * 12
        }
    
    input_df = pd.DataFrame([input_data])
    
    # Encode categorical features
    for col in input_df.columns:
        if col in encoders:
            # Handle unseen labels by setting them to the most frequent or a default
            # Here we just use the transform assuming they are seen
            input_df[col] = encoders[col].transform(input_df[col])
            
    # Ensure correct feature order
    input_df = input_df[features]
    
    # Scale features
    input_scaled = scaler.transform(input_df)
    
    # Predict
    prediction = model.predict(input_scaled)[0]
    probabilities = model.predict_proba(input_scaled)[0]
    
    st.markdown("---")
    st.subheader("🎯 Prediction Result")
    
    res_col1, res_col2 = st.columns(2)
    
    with res_col1:
        if prediction == 1:
            st.success(f"### ✅ Approved\nThe applicant is considered **creditworthy**.")
        else:
            st.error(f"### ❌ Rejected\nThe applicant represents a **higher credit risk**.")
            
    with res_col2:
        st.write("#### Confidence Scores")
        st.write(f"**Approval Probability:** {probabilities[1]*100:.1f}%")
        st.progress(float(probabilities[1]))
        st.write(f"**Rejection Probability:** {probabilities[0]*100:.1f}%")
