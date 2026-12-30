

# Program 3: Classification Model Comparison

import numpy as np
import pandas as pd

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression, RidgeClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Step 1: Load the real dataset
data = load_breast_cancer()

X = pd.DataFrame(data.data, columns=data.feature_names)
y = data.target

print("Dataset Loaded Successfully!")
print("Dataset Shape:", X.shape)

# Step 2: Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Step 3: Feature Scaling
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Step 4: Define Classification Models
models = {
    "Logistic Regression (L2)": LogisticRegression(
        solver="lbfgs",
        max_iter=5000
    ),

    "Ridge Classifier": RidgeClassifier(
        alpha=1.0
    ),

    "Logistic Regression (L1)": LogisticRegression(
        solver="saga",
        l1_ratio=1.0,
        max_iter=10000,
        random_state=42,
        tol=0.001
    )
}

# Step 5: Train and Evaluate Models
results = []

for name, model in models.items():

    print("\nTraining:", name)

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Calculate evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(
        y_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_test, y_pred, zero_division=0
    )

    # Store results
    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

# Step 6: Display Comparison Table
results_df = pd.DataFrame(results)

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

# Step 7: Find Best Performing Model
best_model = results_df.loc[
    results_df["F1 Score"].idxmax()
]

print("\n========== BEST MODEL ==========")
print("Best Model:", best_model["Model"])
print("Best F1 Score:", round(best_model["F1 Score"], 4))

print("\nProgram Executed Successfully!")
