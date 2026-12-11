
import os
import json
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

from imblearn.over_sampling import SMOTE


# 1. PROJECT PATHS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

TRAIN_PATH = os.path.join(BASE_DIR, "dataset", "KDDTrain+.txt")
TEST_PATH = os.path.join(BASE_DIR, "dataset", "KDDTest+.txt")

MODEL_DIR = os.path.join(BASE_DIR, "models")
RESULT_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)


# 2. DATASET COLUMNS

columns = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty"
]


# 3. LOAD DATA

print("\nLoading datasets...")

train_data = pd.read_csv(TRAIN_PATH, names=columns)
test_data = pd.read_csv(TEST_PATH, names=columns)

print("Training shape:", train_data.shape)
print("Testing shape:", test_data.shape)


# 4. NORMALIZE LABELS

for df in [train_data, test_data]:
    df["label"] = (
        df["label"]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.rstrip(".")
    )


# 5. ATTACK CATEGORY MAPPING

attack_mapping = {
    "normal": "Normal",

    "back": "DoS",
    "land": "DoS",
    "neptune": "DoS",
    "pod": "DoS",
    "smurf": "DoS",
    "teardrop": "DoS",
    "mailbomb": "DoS",
    "apache2": "DoS",
    "processtable": "DoS",
    "udpstorm": "DoS",
    "worm": "DoS",

    "ipsweep": "Probe",
    "nmap": "Probe",
    "portsweep": "Probe",
    "satan": "Probe",
    "mscan": "Probe",
    "saint": "Probe",

    "ftp_write": "R2L",
    "httptunnel": "R2L",
    "guess_passwd": "R2L",
    "imap": "R2L",
    "multihop": "R2L",
    "phf": "R2L",
    "spy": "R2L",
    "warezclient": "R2L",
    "warezmaster": "R2L",
    "sendmail": "R2L",
    "named": "R2L",
    "snmpgetattack": "R2L",
    "snmpguess": "R2L",
    "xlock": "R2L",
    "xsnoop": "R2L",

    "buffer_overflow": "U2R",
    "loadmodule": "U2R",
    "perl": "U2R",
    "rootkit": "U2R",
    "ps": "U2R",
    "sqlattack": "U2R",
    "xterm": "U2R"
}

labels = ["Normal", "DoS", "Probe", "R2L", "U2R"]

all_labels = set(train_data["label"]) | set(test_data["label"])
unmapped = all_labels - set(attack_mapping.keys())

if unmapped:
    raise ValueError(f"Unmapped labels: {sorted(unmapped)}")

train_data["category"] = train_data["label"].map(attack_mapping)
test_data["category"] = test_data["label"].map(attack_mapping)


# 6. SPLIT FEATURES AND TARGET

X_train = train_data.drop(
    columns=["label", "difficulty", "category"]
)
y_train = train_data["category"]

X_test = test_data.drop(
    columns=["label", "difficulty", "category"]
)
y_test = test_data["category"]


# 7. DISPLAY ORIGINAL DISTRIBUTION

print("\nORIGINAL TRAINING DISTRIBUTION")
print(y_train.value_counts().reindex(labels, fill_value=0))


# 8. PREPROCESS DATA

categorical_features = ["protocol_type", "service", "flag"]

numeric_features = [
    col for col in X_train.columns
    if col not in categorical_features
]

preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numerical",
            "passthrough",
            numeric_features
        )
    ]
)

print("\nPreprocessing data...")

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)


# 9. APPLY SMOTE TO TRAINING DATA ONLY

print("\nApplying SMOTE...")

smote = SMOTE(
    sampling_strategy="not majority",
    random_state=42,
    k_neighbors=5
)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train_processed,
    y_train
)

print("\nBALANCED TRAINING DISTRIBUTION")
print(
    pd.Series(y_train_resampled)
    .value_counts()
    .reindex(labels, fill_value=0)
)


# 10. TRAIN RANDOM FOREST

print("\nTraining SMOTE Random Forest model...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_resampled, y_train_resampled)


# 11. PREDICTIONS

print("\nMaking predictions...")

predictions = model.predict(X_test_processed)


# 12. EVALUATION

accuracy = accuracy_score(y_test, predictions)

weighted_precision = precision_score(
    y_test, predictions,
    average="weighted",
    zero_division=0
)

weighted_recall = recall_score(
    y_test, predictions,
    average="weighted",
    zero_division=0
)

weighted_f1 = f1_score(
    y_test, predictions,
    average="weighted",
    zero_division=0
)

macro_precision = precision_score(
    y_test, predictions,
    labels=labels,
    average="macro",
    zero_division=0
)

macro_recall = recall_score(
    y_test, predictions,
    labels=labels,
    average="macro",
    zero_division=0
)

macro_f1 = f1_score(
    y_test, predictions,
    labels=labels,
    average="macro",
    zero_division=0
)


# 13. PRINT METRICS

print("\n========== SMOTE MODEL PERFORMANCE ==========")

print(f"Accuracy:           {accuracy * 100:.2f}%")
print(f"Weighted Precision: {weighted_precision * 100:.2f}%")
print(f"Weighted Recall:    {weighted_recall * 100:.2f}%")
print(f"Weighted F1:        {weighted_f1 * 100:.2f}%")

print("\n========== MACRO METRICS ==========")

print(f"Macro Precision: {macro_precision * 100:.2f}%")
print(f"Macro Recall:    {macro_recall * 100:.2f}%")
print(f"Macro F1:        {macro_f1 * 100:.2f}%")


# 14. CLASSIFICATION REPORT

report = classification_report(
    y_test,
    predictions,
    labels=labels,
    target_names=labels,
    zero_division=0,
    output_dict=True
)

print("\n========== CLASSIFICATION REPORT ==========")

print(
    classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=labels,
        zero_division=0
    )
)


# 15. CONFUSION MATRIX

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

print("\n========== CONFUSION MATRIX ==========")
print("Class order:", labels)
print(cm)


# 16. SAVE MODEL SEPARATELY

model_path = os.path.join(
    MODEL_DIR,
    "intrusion_smote_model.pkl"
)

joblib.dump(
    {
        "model": model,
        "preprocessor": preprocessor,
        "classes": labels
    },
    model_path
)

print("\nSMOTE model saved:", model_path)


# 17. SAVE RESULTS

results = {
    "model_name": "Random Forest with SMOTE",
    "classes": labels,
    "accuracy": float(accuracy),
    "weighted_precision": float(weighted_precision),
    "weighted_recall": float(weighted_recall),
    "weighted_f1": float(weighted_f1),
    "macro_precision": float(macro_precision),
    "macro_recall": float(macro_recall),
    "macro_f1": float(macro_f1),
    "classification_report": report,
    "confusion_matrix": cm.tolist()
}

results_path = os.path.join(
    RESULT_DIR,
    "smote_results.json"
)

with open(results_path, "w") as file:
    json.dump(results, file, indent=4)

print("\nResults saved:", results_path)

print("\n========== SMOTE TRAINING COMPLETED ==========")
