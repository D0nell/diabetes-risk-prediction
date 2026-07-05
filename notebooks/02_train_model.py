"""
02_train_model.py
------------------
Preprocesses the data, trains individual ML models, then combines them
into an ENSEMBLE (VotingClassifier) — satisfying the "hybrid/ensemble
ML model" requirement. The trained ensemble is saved to disk so the
optional Streamlit app can load it later.

Models used:
- Logistic Regression   (simple, interpretable linear baseline)
- Random Forest         (tree-based, handles non-linearity well)
- K-Nearest Neighbors   (distance-based, different "family" of model)
- Voting Ensemble       (soft-votes the 3 models above -> hybrid model)

Why an ensemble here? Combining diverse model types often reduces
variance and gives more stable predictions than any single model,
which is exactly the point of this assignment requirement.
"""

import pandas as pd
import numpy as np
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.neighbors import KNeighborsClassifier

# ---- Setup ----
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "diabetes.csv")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
os.makedirs(MODELS_DIR, exist_ok=True)

# ---- Load data ----
df = pd.read_csv(DATA_PATH)

# ---- Clean data: replace biologically-impossible zeros with column median ----
# Glucose, BloodPressure, SkinThickness, Insulin, BMI can't realistically be 0.
# A 0 in these columns really means "not recorded", so we impute with the median.
cols_with_invalid_zeros = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
for col in cols_with_invalid_zeros:
    median_value = df.loc[df[col] != 0, col].median()
    df[col] = df[col].replace(0, median_value)

# ---- Split features / target ----
X = df.drop("Outcome", axis=1)
y = df["Outcome"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---- Scale features (helps Logistic Regression & KNN, harmless for RF) ----
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---- Define individual models ----
log_reg = LogisticRegression(max_iter=1000, random_state=42)
rf = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42)
knn = KNeighborsClassifier(n_neighbors=9)

# ---- Build the ensemble (soft voting = averages predicted probabilities) ----
ensemble = VotingClassifier(
    estimators=[("logreg", log_reg), ("rf", rf), ("knn", knn)],
    voting="soft"
)

# ---- Train everything ----
models = {"Logistic Regression": log_reg, "Random Forest": rf, "KNN": knn, "Ensemble (Voting)": ensemble}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    print(f"Trained: {name}")

# ---- Save artifacts for the evaluation script and the Streamlit app ----
joblib.dump(models, os.path.join(MODELS_DIR, "models.pkl"))
joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
joblib.dump((X_test_scaled, y_test), os.path.join(MODELS_DIR, "test_data.pkl"))
joblib.dump(list(X.columns), os.path.join(MODELS_DIR, "feature_names.pkl"))

print(f"\nAll models + scaler saved to: {MODELS_DIR}")
print("Next step: run 03_evaluate.py to compare performance.")
