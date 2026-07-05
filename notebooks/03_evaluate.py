"""
03_evaluate.py
--------------
Evaluates every trained model (including the ensemble) on the held-out
test set. Produces the metrics table required by the assignment plus
visualizations of the RESULTS (confusion matrices, ROC curves, feature
importance) — satisfying the "Visualization of ... Results" requirement.

Run 02_train_model.py before this script.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, roc_auc_score, ConfusionMatrixDisplay
)

# ---- Setup ----
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

models = joblib.load(os.path.join(MODELS_DIR, "models.pkl"))
X_test_scaled, y_test = joblib.load(os.path.join(MODELS_DIR, "test_data.pkl"))
feature_names = joblib.load(os.path.join(MODELS_DIR, "feature_names.pkl"))

# ---- Compute metrics for every model ----
results = []
roc_data = {}

for name, model in models.items():
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_prob)

    results.append({"Model": name, "Accuracy": acc, "Precision": prec,
                     "Recall": rec, "F1-Score": f1, "ROC-AUC": auc})

    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_data[name] = (fpr, tpr, auc)

results_df = pd.DataFrame(results).sort_values("Accuracy", ascending=False)
print("\n=== Model Performance Comparison ===\n")
print(results_df.to_string(index=False))
results_df.to_csv(os.path.join(PLOTS_DIR, "..", "results_table.csv"), index=False)

# ---- 1. Bar chart comparing all models across metrics ----
metrics_melt = results_df.melt(id_vars="Model", var_name="Metric", value_name="Score")
plt.figure(figsize=(10, 6))
sns.barplot(data=metrics_melt, x="Metric", y="Score", hue="Model")
plt.title("Model Comparison Across Metrics")
plt.ylim(0, 1)
plt.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "05_model_comparison.png"), dpi=150)
plt.close()

# ---- 2. Confusion matrices (one per model) ----
fig, axes = plt.subplots(1, len(models), figsize=(5 * len(models), 4))
for ax, (name, model) in zip(axes, models.items()):
    y_pred = model.predict(X_test_scaled)
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(cm, display_labels=["No Diabetes", "Diabetes"])
    disp.plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title(name)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "06_confusion_matrices.png"), dpi=150)
plt.close()

# ---- 3. ROC curves for all models on one plot ----
plt.figure(figsize=(7, 6))
for name, (fpr, tpr, auc) in roc_data.items():
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc:.2f})")
plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random guess")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "07_roc_curves.png"), dpi=150)
plt.close()

# ---- 4. Feature importance from Random Forest ----
rf_model = models["Random Forest"]
importances = pd.Series(rf_model.feature_importances_, index=feature_names).sort_values()
plt.figure(figsize=(8, 5))
importances.plot(kind="barh", color="teal")
plt.title("Feature Importance (Random Forest)")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "08_feature_importance.png"), dpi=150)
plt.close()

print(f"\nAll evaluation plots saved to: {PLOTS_DIR}")
print("Results table saved to: results_table.csv")
