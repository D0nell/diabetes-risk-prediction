"""
01_eda.py
---------
Exploratory Data Analysis (EDA) for the Pima Indians Diabetes dataset.

This script satisfies the "Visualization of the Datasets" requirement.
Run it first to understand the data before training any models.

Dataset source (secondary source):
Originally from the National Institute of Diabetes and Digestive and
Kidney Diseases. Mirrored here for convenience:
https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv

Columns:
Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI,
DiabetesPedigreeFunction, Age, Outcome (1 = diabetic, 0 = not diabetic)
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ---- Setup ----
DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "diabetes.csv")
PLOTS_DIR = os.path.join(os.path.dirname(__file__), "..", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)
sns.set_style("whitegrid")

# ---- Load data ----
df = pd.read_csv(DATA_PATH)
print("Shape of dataset:", df.shape)
print("\nFirst 5 rows:\n", df.head())
print("\nSummary statistics:\n", df.describe())
print("\nMissing values (NaN check):\n", df.isnull().sum())

# NOTE: This dataset encodes missing values as 0 in columns where 0 is not
# physically possible (Glucose, BloodPressure, SkinThickness, Insulin, BMI).
# We'll flag that here for awareness; it's handled properly in 02_train_model.py
cols_with_invalid_zeros = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
print("\nCount of biologically-impossible zeros per column:")
print((df[cols_with_invalid_zeros] == 0).sum())

# ---- 1. Class balance ----
plt.figure(figsize=(5, 4))
sns.countplot(x="Outcome", data=df, palette="Set2")
plt.title("Class Balance: Diabetic (1) vs Non-Diabetic (0)")
plt.xlabel("Outcome")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "01_class_balance.png"), dpi=150)
plt.close()

# ---- 2. Feature distributions ----
df.hist(figsize=(12, 10), bins=20, edgecolor="black")
plt.suptitle("Feature Distributions", fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "02_feature_distributions.png"), dpi=150)
plt.close()

# ---- 3. Correlation heatmap ----
plt.figure(figsize=(9, 7))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm", square=True)
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "03_correlation_heatmap.png"), dpi=150)
plt.close()

# ---- 4. Boxplots split by outcome (helps spot which features matter most) ----
fig, axes = plt.subplots(2, 4, figsize=(16, 8))
features = [c for c in df.columns if c != "Outcome"]
for ax, feature in zip(axes.flatten(), features):
    sns.boxplot(x="Outcome", y=feature, data=df, ax=ax, palette="Set2")
    ax.set_title(feature)
plt.suptitle("Feature Spread by Outcome", fontsize=16)
plt.tight_layout()
plt.savefig(os.path.join(PLOTS_DIR, "04_boxplots_by_outcome.png"), dpi=150)
plt.close()

print(f"\nAll EDA plots saved to: {PLOTS_DIR}")
