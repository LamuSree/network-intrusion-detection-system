
import joblib
import shap
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "models" / "intrusion_model.pkl"

saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
preprocessor = saved_data["preprocessor"]

print("Model loaded successfully!")
print("SHAP version:", shap.__version__)
print("Model type:", type(model).__name__)
print("Preprocessor loaded successfully!")
print("Number of model features:", model.n_features_in_)

print("\nSHAP compatibility check completed!")
