

import streamlit as st
import requests

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>
.stApp {
    background-color: #101827;
    color: white;
}
h1, h2, h3, p, label {
    color: white !important;
}
div.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    width: 100%;
    height: 45px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)

st.title("📊 Customer Churn Prediction")
st.write("Predict whether a customer is likely to leave the company.")

st.divider()

with st.form("churn_form"):

    st.subheader("Customer Information")

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox("Gender", ["Female", "Male"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.number_input("Tenure (Months)", 0, 100, 12)

    with col2:
        phone = st.selectbox("Phone Service", ["Yes", "No"])
        multiple = st.selectbox(
            "Multiple Lines",
            ["No", "No phone service", "Yes"]
        )
        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )
        security = st.selectbox(
            "Online Security",
            ["No", "No internet service", "Yes"]
        )
        backup = st.selectbox(
            "Online Backup",
            ["No", "No internet service", "Yes"]
        )

    with col3:
        device = st.selectbox(
            "Device Protection",
            ["No", "No internet service", "Yes"]
        )
        tech = st.selectbox(
            "Tech Support",
            ["No", "No internet service", "Yes"]
        )
        tv = st.selectbox(
            "Streaming TV",
            ["No", "No internet service", "Yes"]
        )
        movies = st.selectbox(
            "Streaming Movies",
            ["No", "No internet service", "Yes"]
        )

    st.divider()
    st.subheader("Billing Information")

    col4, col5 = st.columns(2)

    with col4:
        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )
        paperless = st.selectbox(
            "Paperless Billing", ["Yes", "No"]
        )

    with col5:
        payment = st.selectbox(
            "Payment Method",
            [
                "Bank transfer (automatic)",
                "Credit card (automatic)",
                "Electronic check",
                "Mailed check"
            ]
        )

    col6, col7 = st.columns(2)

    with col6:
        monthly = st.number_input(
            "Monthly Charges", min_value=0.0, value=70.0
        )

    with col7:
        total = st.number_input(
            "Total Charges", min_value=0.0, value=840.0
        )

    submitted = st.form_submit_button("Predict Churn")

if submitted:

    customer_data = {
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": device,
        "TechSupport": tech,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=customer_data,
            timeout=10
        )

        response.raise_for_status()
        result = response.json()

        st.divider()
        st.subheader("Prediction Result")

        if result["prediction"] == "Likely to Leave":
            st.error("⚠️ This customer is likely to leave.")
        else:
            st.success("✅ This customer is likely to stay.")

        probability = result["churn_probability"]

        st.metric("Churn Probability", f"{probability:.2f}%")
        st.progress(float(probability) / 100)

    except requests.exceptions.RequestException as e:
        st.error(
            "Could not connect to the prediction API. "
            "Please make sure the FastAPI server is running."
        )
        st.caption(str(e))
