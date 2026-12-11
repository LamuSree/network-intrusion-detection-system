
import pandas as pd
import joblib
import json
import os

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# ==========================================
# NETWORK INTRUSION DETECTION
# STEP 12: RANDOM FOREST MODEL TRAINING
# ==========================================

# Dataset paths
train_path = "dataset/KDDTrain+.txt"
test_path = "dataset/KDDTest+.txt"

# Column names
columns = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised",
    "root_shell", "su_attempted", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count",
    "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate",
    "srv_diff_host_rate", "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty"
]

# 1. Load datasets
print("Loading datasets...")

train_data = pd.read_csv(train_path, names=columns, header=None)
test_data = pd.read_csv(test_path, names=columns, header=None)

# 2. Convert labels
train_data["label"] = train_data["label"].apply(
    lambda x: 0 if x == "normal" else 1
)

test_data["label"] = test_data["label"].apply(
    lambda x: 0 if x == "normal" else 1
)

# 3. Separate features and labels
X_train = train_data.drop(columns=["label", "difficulty"])
y_train = train_data["label"]

X_test = test_data.drop(columns=["label", "difficulty"])
y_test = test_data["label"]

# 4. Identify categorical columns
categorical_columns = ["protocol_type", "service", "flag"]

numerical_columns = [
    col for col in X_train.columns
    if col not in categorical_columns
]

# 5. Encode categorical features
print("Preprocessing datasets...")

preprocessor = ColumnTransformer(
    transformers=[
        ("categorical",
         OneHotEncoder(handle_unknown="ignore"),
         categorical_columns),
        ("numerical", "passthrough", numerical_columns)
    ]
)

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

# 6. Create Random Forest model
print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced"
)

# 7. Train model
model.fit(X_train_processed, y_train)

print("Model training completed!")

# 8. Predict test data
print("\nTesting model...")

y_pred = model.predict(X_test_processed)

# 9. Evaluate model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred, zero_division=0)
recall = recall_score(y_test, y_pred, zero_division=0)
f1 = f1_score(y_test, y_pred, zero_division=0)

print("\n========== MODEL PERFORMANCE ==========")

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1 Score:  {f1 * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["Normal", "Attack"],
    zero_division=0
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 10. Save trained model and preprocessor
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

joblib.dump(
    {"model": model, "preprocessor": preprocessor},
    "models/intrusion_model.pkl"
)

# 11. Save evaluation results
results = {
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "confusion_matrix": confusion_matrix(y_test, y_pred).tolist()
}

with open("results/results.json", "w") as file:
    json.dump(results, file, indent=4)

print("\nTrained model saved successfully!")
print("Results saved successfully!")
