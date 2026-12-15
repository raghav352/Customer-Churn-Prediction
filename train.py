
# ==========================================
# CUSTOMER CHURN PREDICTION
# DATA PREPROCESSING AND MODEL TRAINING
# ==========================================

# STEP 1: IMPORT LIBRARIES

import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.base import clone

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from xgboost import XGBClassifier


# STEP 2: LOAD DATASET

df = pd.read_csv("data/Telco-Customer-Churn.csv")

print("Dataset Shape:", df.shape)


# STEP 3: DATA CLEANING

# Remove unnecessary customer ID
df.drop(columns=["customerID"], inplace=True)

# Convert TotalCharges into numerical format
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"], errors="coerce"
)

# Convert target into 0 and 1
y = df["Churn"].map({
    "No": 0,
    "Yes": 1
})

# Separate input features
X = df.drop(columns=["Churn"])

print("\nMissing values:")
print(X.isnull().sum())


# STEP 4: IDENTIFY FEATURE TYPES

numeric_features = [
    "SeniorCitizen",
    "tenure",
    "MonthlyCharges",
    "TotalCharges"
]

categorical_features = [
    col for col in X.columns
    if col not in numeric_features
]


# STEP 5: PREPROCESSING

# Numerical preprocessing
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Categorical preprocessing
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Combine both transformers
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)


# STEP 6: SPLIT DATA

# 80% development data and 20% final test data
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Divide development data into training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val, y_train_val,
    test_size=0.20,
    random_state=42,
    stratify=y_train_val
)

print("\nTraining Records:", len(X_train))
print("Validation Records:", len(X_val))
print("Testing Records:", len(X_test))


# STEP 7: DEFINE MACHINE LEARNING MODELS

positive_weight = (
    y_train.value_counts()[0] /
    y_train.value_counts()[1]
)

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=positive_weight,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}


# STEP 8: TRAIN AND VALIDATE MODELS

validation_results = []

best_model_name = None
best_f1 = -1

for name, algorithm in models.items():

    print("\nTraining:", name)

    pipeline = Pipeline(steps=[
        ("preprocessor", clone(preprocessor)),
        ("classifier", clone(algorithm))
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_val)

    accuracy = accuracy_score(y_val, predictions)

    precision = precision_score(
        y_val, predictions, zero_division=0
    )

    recall = recall_score(
        y_val, predictions, zero_division=0
    )

    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    print("Accuracy:", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall:", round(recall, 4))
    print("F1 Score:", round(f1, 4))

    validation_results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    # Select best model using validation F1
    if f1 > best_f1:
        best_f1 = f1
        best_model_name = name


# STEP 9: SELECT BEST MODEL

print("\nBest Model:", best_model_name)
print("Validation F1 Score:", round(best_f1, 4))


# STEP 10: RETRAIN SELECTED MODEL
# Use training + validation data

final_model = Pipeline(steps=[
    ("preprocessor", clone(preprocessor)),
    ("classifier", clone(models[best_model_name]))
])

final_model.fit(X_train_val, y_train_val)


# STEP 11: FINAL TEST EVALUATION

test_predictions = final_model.predict(X_test)

accuracy = accuracy_score(y_test, test_predictions)

precision = precision_score(
    y_test, test_predictions, zero_division=0
)

recall = recall_score(
    y_test, test_predictions, zero_division=0
)

f1 = f1_score(
    y_test, test_predictions, zero_division=0
)

print("\n========== FINAL TEST RESULTS ==========")

print("Selected Model:", best_model_name)
print("Accuracy:", round(accuracy, 4))
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    target_names=["No Churn", "Churn"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, test_predictions))


# STEP 12: SAVE MODEL AND RESULTS

os.makedirs("models", exist_ok=True)

joblib.dump(
    final_model,
    "models/best_model.joblib"
)

pd.DataFrame(validation_results).to_csv(
    "models/model_comparison.csv",
    index=False
)

pd.DataFrame([{
    "Selected Model": best_model_name,
    "Test Accuracy": accuracy,
    "Test Precision": precision,
    "Test Recall": recall,
    "Test F1 Score": f1
}]).to_csv(
    "models/final_test_results.csv",
    index=False
)

print("\nModel saved successfully!")
print("Training completed successfully!")
