
import os
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_PATH = os.path.join(
    BASE_DIR, "dataset", "UNSW_NB15_training-set.csv"
)

TEST_PATH = os.path.join(
    BASE_DIR, "dataset", "UNSW_NB15_testing-set.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)


# ==========================================
# 2. LOAD DATA
# ==========================================

print("\nLoading UNSW-NB15 dataset...")

if not os.path.exists(TRAIN_PATH):
    raise FileNotFoundError(TRAIN_PATH)

if not os.path.exists(TEST_PATH):
    raise FileNotFoundError(TEST_PATH)

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)

train_df.columns = train_df.columns.str.strip()
test_df.columns = test_df.columns.str.strip()

print("Training shape:", train_df.shape)
print("Testing shape:", test_df.shape)


# ==========================================
# 3. PREPARE ATTACK LABELS
# ==========================================

def prepare_labels(df):

    required = {"attack_cat", "label"}

    if not required.issubset(df.columns):
        raise ValueError("Dataset must contain attack_cat and label columns")

    attack = (
        df["attack_cat"]
        .fillna("")
        .astype(str)
        .str.strip()
        .str.lower()
    )

    binary = pd.to_numeric(df["label"], errors="coerce")

    # Normal records have an empty or '-' attack category.
    attack = attack.replace({"": "normal", "-": "normal"})

    if binary.isna().any():
        raise ValueError("Invalid values found in binary label column")

    if ((binary == 0) & (attack != "normal")).any():
        raise ValueError("Inconsistent normal labels detected")

    if ((binary == 1) & (attack == "normal")).any():
        raise ValueError("Attack records have Normal attack_cat labels")

    return attack.str.title().replace({
        "Dos": "DoS"
    })


y_train = prepare_labels(train_df)
y_test = prepare_labels(test_df)

print("\nTraining class distribution:")
print(y_train.value_counts())


# ==========================================
# 4. SELECT FEATURES
# ==========================================

# Exclude identifiers and target columns.
drop_columns = ["id", "attack_cat", "label"]

X_train = train_df.drop(columns=drop_columns, errors="ignore")
X_test = test_df.drop(columns=drop_columns, errors="ignore")

# Ensure testing features match training features.
if set(X_train.columns) != set(X_test.columns):
    raise ValueError("Training and testing feature columns do not match")

X_test = X_test[X_train.columns]

feature_columns = X_train.columns.tolist()

print("\nNumber of input features:", len(feature_columns))


# ==========================================
# 5. IDENTIFY FEATURE TYPES
# ==========================================

categorical_features = X_train.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numeric_features = [
    col for col in X_train.columns
    if col not in categorical_features
]

print("Categorical features:", categorical_features)
print("Numerical features:", len(numeric_features))


# ==========================================
# 6. PREPROCESSING PIPELINE
# ==========================================

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("numerical", numeric_pipeline, numeric_features),
    ("categorical", categorical_pipeline, categorical_features)
])


# ==========================================
# 7. TRANSFORM DATA
# ==========================================

print("\nPreprocessing training data...")

X_train_processed = preprocessor.fit_transform(X_train)

X_test_processed = preprocessor.transform(X_test)

print("Processed training shape:", X_train_processed.shape)
print("Processed testing shape:", X_test_processed.shape)


# ==========================================
# 8. TRAIN RANDOM FOREST
# ==========================================

print("\nTraining Random Forest model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1,
    class_weight="balanced_subsample"
)

model.fit(X_train_processed, y_train)

print("Training completed successfully!")


# ==========================================
# 9. PREDICTIONS
# ==========================================

print("\nPredicting testing records...")

predictions = model.predict(X_test_processed)


# ==========================================
# 10. EVALUATION
# ==========================================

accuracy = accuracy_score(y_test, predictions)

precision = precision_score(
    y_test, predictions,
    average="weighted", zero_division=0
)

recall = recall_score(
    y_test, predictions,
    average="weighted", zero_division=0
)

f1 = f1_score(
    y_test, predictions,
    average="weighted", zero_division=0
)

macro_f1 = f1_score(
    y_test, predictions,
    average="macro", zero_division=0
)

print("\n========== UNSW-NB15 RESULTS ==========")

print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision * 100:.2f}%")
print(f"Recall:    {recall * 100:.2f}%")
print(f"F1 Score:  {f1 * 100:.2f}%")
print(f"Macro F1:  {macro_f1 * 100:.2f}%")


# ==========================================
# 11. CLASSIFICATION REPORT
# ==========================================

classes = [str(c) for c in model.classes_]

print("\nClassification Report:")

print(classification_report(
    y_test,
    predictions,
    labels=classes,
    zero_division=0
))

report = classification_report(
    y_test,
    predictions,
    labels=classes,
    zero_division=0,
    output_dict=True
)


# ==========================================
# 12. CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(
    y_test,
    predictions,
    labels=classes
)

print("\nConfusion Matrix:")
print(cm)


# ==========================================
# 13. SAVE MODEL AND PREPROCESSOR
# ==========================================

model_path = os.path.join(
    MODEL_DIR, "unsw_nb15_model.pkl"
)

joblib.dump({
    "model": model,
    "preprocessor": preprocessor,
    "classes": classes,
    "feature_columns": feature_columns
}, model_path)

print("\nModel saved:", model_path)


# ==========================================
# 14. SAVE RESULTS
# ==========================================

results = {
    "dataset": "UNSW-NB15",
    "model": "Random Forest",
    "classes": classes,
    "accuracy": float(accuracy),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "macro_f1": float(macro_f1),
    "classification_report": report,
    "confusion_matrix": cm.tolist()
}

results_path = os.path.join(
    RESULT_DIR, "unsw_nb15_results.json"
)

with open(results_path, "w") as file:
    json.dump(results, file, indent=4)

print("\nResults saved:", results_path)

print("\n======================================")
print("UNSW-NB15 MODEL TRAINING COMPLETED")
print("======================================")
