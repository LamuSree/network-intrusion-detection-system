
import os
import joblib

model_path = os.path.join(
    "models",
    "intrusion_balanced_rf_model.pkl"
)

if not os.path.exists(model_path):
    raise FileNotFoundError(
        f"Model not found: {model_path}"
    )

saved_data = joblib.load(model_path)

print("\n========== NETGUARD MODEL CHECK ==========")

print("Model file loaded successfully!")

print("\nAvailable components:")
print(saved_data.keys())

model = saved_data["model"]
preprocessor = saved_data["preprocessor"]

print("\nModel type:")
print(type(model).__name__)

print("\nPreprocessor:")
print(type(preprocessor).__name__)

print("\nModel categories:")

if "classes" in saved_data:
    print(saved_data["classes"])
else:
    print(model.classes_)

print("\nModel verification completed!")
