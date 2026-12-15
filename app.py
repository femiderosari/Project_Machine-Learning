import streamlit as st
import pandas as pd
import torch

st.set_page_config(page_title="Prediksi Churn Pelanggan", page_icon="📉")


@st.cache_resource
def load_model():
    # file .pth berisi dict: model (pipeline sklearn), num_cols, cat_cols, target
    ckpt = torch.load("model_terbaik.pth", map_location="cpu", weights_only=False)
    return ckpt["model"]


model = load_model()

st.title("📉 Prediksi Churn Pelanggan Telco")
st.caption("Model: Random Forest (pipeline scikit-learn). Hasil berupa perkiraan, bukan angka pasti.")

col1, col2 = st.columns(2)
with col1:
    gender = st.selectbox("Gender", ["Female", "Male"])
    senior = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Partner", ["Yes", "No"])
    dependents = st.selectbox("Dependents", ["Yes", "No"])
    tenure = st.number_input("Tenure (bulan)", 0, 72, 12)
    phone = st.selectbox("Phone Service", ["Yes", "No"])
    multi = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
    internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
with col2:
    backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
    protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
    support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
    tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
    movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
    payment = st.selectbox("Payment Method", [
        "Electronic check", "Mailed check",
        "Bank transfer (automatic)", "Credit card (automatic)"])
    monthly = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
    total = st.number_input("Total Charges", 0.0, 10000.0, 800.0)

if st.button("Prediksi"):
    data = pd.DataFrame([{
        "gender": gender, "SeniorCitizen": senior, "Partner": partner,
        "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
        "MultipleLines": multi, "InternetService": internet,
        "OnlineSecurity": security, "OnlineBackup": backup,
        "DeviceProtection": protection, "TechSupport": support,
        "StreamingTV": tv, "StreamingMovies": movies, "Contract": contract,
        "PaperlessBilling": paperless, "PaymentMethod": payment,
        "MonthlyCharges": monthly, "TotalCharges": total}])
    proba = model.predict_proba(data)[0][1]
    if proba >= 0.5:
        st.error(f"Pelanggan diprediksi CHURN (probabilitas {proba:.1%})")
    else:
        st.success(f"Pelanggan diprediksi TIDAK CHURN (probabilitas churn {proba:.1%})")
    st.progress(float(proba))
