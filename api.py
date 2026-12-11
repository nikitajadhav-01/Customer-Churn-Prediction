
import pandas as pd
import joblib

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel

# Project folder
BASE_DIR = Path(__file__).resolve().parent

# Load saved model files
model = joblib.load(BASE_DIR / "customer_churn_model.pkl")
scaler = joblib.load(BASE_DIR / "customer_churn_scaler.pkl")
feature_columns = joblib.load(BASE_DIR / "customer_churn_columns.pkl")

# Create FastAPI app
app = FastAPI(
    title="Customer Churn Prediction API",
    description="API for predicting customer churn",
    version="1.0"
)

# Input data format
class CustomerData(BaseModel):
    gender: str = "Female"
    SeniorCitizen: int = 0
    Partner: str = "Yes"
    Dependents: str = "No"
    tenure: int = 12
    PhoneService: str = "Yes"
    MultipleLines: str = "No"
    InternetService: str = "DSL"
    OnlineSecurity: str = "No"
    OnlineBackup: str = "No"
    DeviceProtection: str = "No"
    TechSupport: str = "No"
    StreamingTV: str = "No"
    StreamingMovies: str = "No"
    Contract: str = "Month-to-month"
    PaperlessBilling: str = "Yes"
    PaymentMethod: str = "Electronic check"
    MonthlyCharges: float = 70.0
    TotalCharges: float = 840.0


@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running!"
    }


@app.post("/predict")
def predict_churn(customer: CustomerData):

    customer_data = pd.DataFrame([customer.model_dump()])

    categories = {
        "gender": ["Female", "Male"],
        "Partner": ["No", "Yes"],
        "Dependents": ["No", "Yes"],
        "PhoneService": ["No", "Yes"],
        "MultipleLines": ["No", "No phone service", "Yes"],
        "InternetService": ["DSL", "Fiber optic", "No"],
        "OnlineSecurity": ["No", "No internet service", "Yes"],
        "OnlineBackup": ["No", "No internet service", "Yes"],
        "DeviceProtection": ["No", "No internet service", "Yes"],
        "TechSupport": ["No", "No internet service", "Yes"],
        "StreamingTV": ["No", "No internet service", "Yes"],
        "StreamingMovies": ["No", "No internet service", "Yes"],
        "Contract": ["Month-to-month", "One year", "Two year"],
        "PaperlessBilling": ["No", "Yes"],
        "PaymentMethod": [
            "Bank transfer (automatic)",
            "Credit card (automatic)",
            "Electronic check",
            "Mailed check"
        ]
    }

    for column, values in categories.items():
        customer_data[column] = pd.Categorical(
            customer_data[column],
            categories=values
        )

    encoded_data = pd.get_dummies(
        customer_data,
        drop_first=True,
        dtype=int
    )

    encoded_data = encoded_data.reindex(
        columns=feature_columns,
        fill_value=0
    )

    scaled_data = scaler.transform(encoded_data)

    prediction = int(model.predict(scaled_data)[0])
    probability = float(model.predict_proba(scaled_data)[0][1])

    result = "Likely to Leave" if prediction == 1 else "Likely to Stay"

    return {
        "prediction": result,
        "churn_probability": round(probability * 100, 2)
    }
