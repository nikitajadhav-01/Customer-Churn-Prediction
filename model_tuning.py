

import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score
)

from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent

# 1. Load dataset
df = pd.read_csv(BASE_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv")

# 2. Preprocessing
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())
df.drop("customerID", axis=1, inplace=True)
df["Churn"] = df["Churn"].map({"No": 0, "Yes": 1})

X = pd.get_dummies(df.drop("Churn", axis=1), drop_first=True, dtype=int)
y = df["Churn"]

# 3. Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Scale data
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

# 5. Tune Logistic Regression
print("Tuning Logistic Regression...")

lr_params = {
    "C": [0.01, 0.1, 1, 10],
    "solver": ["liblinear", "lbfgs"]
}

lr_search = GridSearchCV(
    LogisticRegression(max_iter=2000, class_weight="balanced"),
    lr_params,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)
lr_search.fit(X_train_scaled, y_train)

# 6. Tune XGBoost
print("Tuning XGBoost...")

xgb_params = {
    "n_estimators": [100, 200],
    "max_depth": [3, 4, 5],
    "learning_rate": [0.03, 0.05, 0.1]
}

xgb_search = GridSearchCV(
    XGBClassifier(random_state=42, eval_metric="logloss"),
    xgb_params,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)
xgb_search.fit(X_train, y_train)

# 7. Evaluate tuned models
models = {
    "Tuned Logistic Regression": (lr_search.best_estimator_, X_test_scaled),
    "Tuned XGBoost": (xgb_search.best_estimator_, X_test)
}

results = []

for name, (model, test_data) in models.items():
    predictions = model.predict(test_data)
    probabilities = model.predict_proba(test_data)[:, 1]

    results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(y_test, predictions),
        "Recall": recall_score(y_test, predictions),
        "F1 Score": f1_score(y_test, predictions),
        "ROC AUC": roc_auc_score(y_test, probabilities)
    })

print("\nTUNED MODEL COMPARISON")
print(pd.DataFrame(results).round(4).to_string(index=False))

# 8. Save best Logistic Regression model and scaler
best_model = lr_search.best_estimator_

joblib.dump(best_model, BASE_DIR / "customer_churn_model.pkl")
joblib.dump(scaler, BASE_DIR / "customer_churn_scaler.pkl")
joblib.dump(X.columns.tolist(), BASE_DIR / "customer_churn_columns.pkl")

print("\nBest Logistic Regression model saved successfully!")
print("Model: customer_churn_model.pkl")
print("Scaler: customer_churn_scaler.pkl")
print("Columns: customer_churn_columns.pkl")
print("\nBest Parameters:", lr_search.best_params_)
