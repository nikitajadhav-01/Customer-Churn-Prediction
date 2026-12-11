# Customer Churn Prediction

An end-to-end Machine Learning project that predicts whether a telecom customer is likely to leave the company.

## Live Project Links

- **Live Dashboard:** [Open Customer Churn Dashboard](https://customer-churn-prediction-k7pog9l6c3ttmurkcdqmre.streamlit.app/)
- **GitHub Repository:** [View Source Code](https://github.com/nikitajadhav-01/Customer-Churn-Prediction)
- **Live API Documentation:** [Explore FastAPI](https://customer-churn-api-8ywi.onrender.com/docs)

## Project Overview

Customer churn is a major challenge for telecom companies. This project uses machine learning to identify customers who may leave, helping businesses take proactive retention measures.

## Features

- Data cleaning and preprocessing
- Exploratory Data Analysis (EDA)
- Logistic Regression, Random Forest and XGBoost comparison
- Hyperparameter tuning using GridSearchCV
- Customer churn prediction
- FastAPI REST API
- Interactive Streamlit dashboard
- Churn probability visualization

## Machine Learning Models

Models evaluated:
- Logistic Regression
- Random Forest
- XGBoost

**Best tuned model:** Logistic Regression

| Metric | Score |
|---|---:|
| Accuracy | 73.95% |
| Precision | 50.60% |
| Recall | 78.34% |
| F1 Score | 61.49% |
| ROC AUC | 84.12% |

*Results are based on the project's test dataset.*

## Technologies Used

- Python
- Pandas, NumPy
- Scikit-learn
- XGBoost
- Matplotlib, Seaborn, Plotly
- Streamlit
- FastAPI
- Uvicorn
- Joblib

## Project Structure

```text
Customer-Churn-Prediction/
│
├── Customer_Churn_Prediction.ipynb
├── app.py
├── api.py
├── model_evaluation.py
├── model_tuning.py
├── customer_churn_model.pkl
├── customer_churn_scaler.pkl
├── customer_churn_columns.pkl
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── requirements.txt
└── README.md
```

## How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/nikitajadhav-01/Customer-Churn-Prediction.git
```

### 2. Open project folder

```bash
cd Customer-Churn-Prediction
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Start FastAPI

```bash
python -m uvicorn api:app --reload
```

API documentation:

http://127.0.0.1:8000/docs

### 5. Start Streamlit

Open a second terminal in the project folder:

```bash
python -m streamlit run app.py
```

## Sample Prediction

The application returns:
- Prediction: Likely to Stay / Likely to Leave
- Churn Probability (%)

## Future Improvements

- Add model monitoring
- Improve prediction performance
- Add more customer analytics

## Author

**Nikita Jadhav**

GitHub: https://github.com/nikitajadhav-01
