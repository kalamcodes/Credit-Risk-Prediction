import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# 1. Load Dataset
# ==========================================

df = pd.read_csv("credit_risk_dataset.csv")

print("Dataset loaded successfully!")
print(f"Total Records: {len(df)}")

print("\nFirst 5 Records:")
print(df.head())


# ==========================================
# 2. Separate Features and Target
# ==========================================

X = df[["Income", "CreditScore", "LoanAmount"]]
y = df["Risk"]


# ==========================================
# 3. Split Dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 4. Feature Scaling
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# ==========================================
# 5. Train Logistic Regression Model
# ==========================================

model = LogisticRegression(max_iter=1000)

model.fit(X_train_scaled, y_train)


# ==========================================
# 6. Make Predictions
# ==========================================

y_pred = model.predict(X_test_scaled)


# ==========================================
# 7. Model Evaluation
# ==========================================

accuracy = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("\n==========================================")
print("       CREDIT RISK MODEL RESULTS")
print("==========================================")

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Low Risk", "High Risk"]
))


# ==========================================
# 8. Save Model and Scaler
# ==========================================

joblib.dump(model, "credit_risk_model.pkl")
joblib.dump(scaler, "credit_risk_scaler.pkl")

print("\n==========================================")
print("Model and scaler saved successfully!")
print("==========================================")

print("\nFiles created:")
print("1. credit_risk_model.pkl")
print("2. credit_risk_scaler.pkl")