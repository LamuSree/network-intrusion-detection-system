import joblib
import shap
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "intrusion_model.pkl"
DATA_PATH = BASE_DIR / "dataset" / "KDDTest+.txt"

# NSL-KDD column names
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

# Load model
saved_data = joblib.load(MODEL_PATH)
model = saved_data["model"]
preprocessor = saved_data["preprocessor"]

# Load one test record
data = pd.read_csv(DATA_PATH, header=None, names=columns)
features = data.iloc[:, :41]

# Preprocess one record
X_one = preprocessor.transform(features.iloc[[0]])

if hasattr(X_one, "toarray"):
    X_one = X_one.toarray()

# Calculate SHAP values
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_one)

class_index = list(model.classes_).index(1)

if isinstance(shap_values, list):
    values = shap_values[class_index][0]
elif shap_values.ndim == 3:
    values = shap_values[0, :, class_index]
else:
    values = shap_values[0]

print("\nSHAP ANALYSIS SUCCESSFUL!")
print("Original record label:", data.iloc[0]["label"])
print("Model prediction:", model.predict(X_one)[0])
print("Number of SHAP feature contributions:", len(values))

feature_names = preprocessor.get_feature_names_out()

results = pd.DataFrame({
    "Feature": feature_names,
    "SHAP Contribution": values
})

results["Absolute Contribution"] = results["SHAP Contribution"].abs()

print("\nTop 10 influential features:")
print(
    results.sort_values(
        "Absolute Contribution", ascending=False
    )[["Feature", "SHAP Contribution"]].head(10).to_string(index=False)
)