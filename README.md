# Customer Churn Prediction

## Project Overview
This Machine Learning project predicts whether a customer is likely to leave a telecom company (Customer Churn) using customer demographic and service-related information.

## Dataset
IBM Telco Customer Churn Dataset

- Total Records: 7,043
- Features: 20
- Target: Churn (Yes/No)

## Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Data Preprocessing
- Handled missing values in TotalCharges
- Removed customerID
- Encoded categorical features using One-Hot Encoding
- Applied StandardScaler for Logistic Regression
- Split data into training and testing sets

## Machine Learning Models
- Logistic Regression
- Decision Tree
- Random Forest

## Model Evaluation

| Model | Accuracy | Recall | F1 Score |
|---|---:|---:|---:|
| Logistic Regression | 73.88% | 78.07% | 61.34% |
| Decision Tree | 73.17% | 48.13% | 48.78% |
| Random Forest | 78.92% | 49.73% | 55.61% |

## Best Model
Logistic Regression was selected based on its higher Recall and F1 Score.

## Project Files
- Customer_Churn_Prediction.ipynb
- WA_Fn-UseC_-Telco-Customer-Churn.csv
- customer_churn_model.pkl
- customer_churn_scaler.pkl
- customer_churn_columns.pkl
- README.md

## Author
Machine Learning Project
