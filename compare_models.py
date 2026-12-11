
import os
import json
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULT_DIR = os.path.join(BASE_DIR, "results")
OUTPUT_DIR = os.path.join(RESULT_DIR, "comparison")

os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------
# 2. LOAD MODEL RESULTS
# --------------------------------------------------

result_files = {
    "Original Random Forest": "multiclass_results.json",
    "Random Forest + SMOTE": "smote_results.json",
    "Balanced Random Forest": "balanced_rf_results.json"
}

model_results = {}

print("\nLoading model evaluation results...")

for model_name, filename in result_files.items():

    file_path = os.path.join(RESULT_DIR, filename)

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Result file not found: {file_path}"
        )

    with open(file_path, "r", encoding="utf-8") as file:
        model_results[model_name] = json.load(file)

    print(f"Loaded: {model_name}")


# --------------------------------------------------
# 3. EXTRACT MODEL METRICS
# --------------------------------------------------

comparison_data = []

for model_name, result in model_results.items():

    report = result["classification_report"]

    row = {
        "Model": model_name,
        "Accuracy (%)": result["accuracy"] * 100,
        "Weighted F1 (%)": result["weighted_f1"] * 100,
        "Macro F1 (%)": result["macro_f1"] * 100,
        "Macro Recall (%)": result["macro_recall"] * 100,
        "R2L Recall (%)": report["R2L"]["recall"] * 100,
        "U2R Recall (%)": report["U2R"]["recall"] * 100
    }

    comparison_data.append(row)


# --------------------------------------------------
# 4. CREATE COMPARISON DATAFRAME
# --------------------------------------------------

df = pd.DataFrame(comparison_data)

metric_columns = [
    "Accuracy (%)",
    "Weighted F1 (%)",
    "Macro F1 (%)",
    "Macro Recall (%)",
    "R2L Recall (%)",
    "U2R Recall (%)"
]

df[metric_columns] = df[metric_columns].round(2)

print("\n========== MODEL COMPARISON ==========")
print(df.to_string(index=False))


# --------------------------------------------------
# 5. IDENTIFY BEST MODEL BY MACRO F1
# --------------------------------------------------

best_index = df["Macro F1 (%)"].idxmax()

best_model = df.loc[best_index, "Model"]
best_score = df.loc[best_index, "Macro F1 (%)"]

print("\n========== BEST MODEL ==========")
print("Best model based on Macro F1:", best_model)
print("Macro F1 Score:", str(best_score) + "%")


# --------------------------------------------------
# 6. SAVE COMPARISON CSV
# --------------------------------------------------

csv_path = os.path.join(
    OUTPUT_DIR,
    "model_comparison.csv"
)

df.to_csv(csv_path, index=False)

print("\nComparison CSV saved:", csv_path)


# --------------------------------------------------
# 7. SAVE COMPARISON JSON
# --------------------------------------------------

json_path = os.path.join(
    OUTPUT_DIR,
    "model_comparison.json"
)

with open(json_path, "w", encoding="utf-8") as file:

    json.dump(
        {
            "models": comparison_data,
            "best_model_by_macro_f1": best_model,
            "best_macro_f1": float(best_score)
        },
        file,
        indent=4
    )

print("Comparison JSON saved:", json_path)


# --------------------------------------------------
# 8. CREATE MAIN MODEL COMPARISON CHART
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(15, 8))

df.set_index("Model")[metric_columns].plot(
    kind="bar",
    ax=ax,
    width=0.75
)

ax.set_title(
    "NETGUARD - Machine Learning Model Comparison",
    fontsize=17,
    fontweight="bold",
    pad=18
)

ax.set_xlabel(
    "Machine Learning Models",
    fontsize=12
)

ax.set_ylabel(
    "Performance (%)",
    fontsize=12
)

ax.set_ylim(0, 100)
ax.set_xticklabels(
    df["Model"],
    rotation=0,
    ha="center"
)

ax.legend(
    title="Evaluation Metrics",
    loc="upper left",
    bbox_to_anchor=(1.01, 1),
    fontsize=9
)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

ax.set_axisbelow(True)

fig.tight_layout()

chart_path = os.path.join(
    OUTPUT_DIR,
    "model_comparison_chart.png"
)

fig.savefig(
    chart_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

print("\nMain comparison chart saved:", chart_path)


# --------------------------------------------------
# 9. CREATE MINORITY ATTACK RECALL CHART
# --------------------------------------------------

fig, ax = plt.subplots(figsize=(12, 7))

minority_metrics = [
    "R2L Recall (%)",
    "U2R Recall (%)"
]

df.set_index("Model")[minority_metrics].plot(
    kind="bar",
    ax=ax,
    width=0.65
)

ax.set_title(
    "NETGUARD - Minority Attack Detection Comparison",
    fontsize=16,
    fontweight="bold",
    pad=18
)

ax.set_xlabel(
    "Machine Learning Models",
    fontsize=12
)

ax.set_ylabel(
    "Recall (%)",
    fontsize=12
)

ax.set_ylim(0, 100)

ax.set_xticklabels(
    df["Model"],
    rotation=0,
    ha="center"
)

ax.legend(
    title="Attack Categories",
    loc="upper left",
    bbox_to_anchor=(1.01, 1)
)

ax.grid(
    axis="y",
    linestyle="--",
    alpha=0.4
)

ax.set_axisbelow(True)

fig.tight_layout()

minority_chart_path = os.path.join(
    OUTPUT_DIR,
    "minority_attack_comparison.png"
)

fig.savefig(
    minority_chart_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()
plt.close(fig)

print(
    "\nMinority attack chart saved:",
    minority_chart_path
)


# --------------------------------------------------
# 10. COMPLETION
# --------------------------------------------------

print("\n========== COMPARISON COMPLETED ==========")

print("\nGenerated files:")
print("1. model_comparison.csv")
print("2. model_comparison.json")
print("3. model_comparison_chart.png")
print("4. minority_attack_comparison.png")

print("\nOutput folder:", OUTPUT_DIR)
