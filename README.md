# Diabetes Risk Prediction — ML Project

A machine learning project that predicts whether a patient is at risk of
diabetes based on basic health measurements.

## 1. Real-World Problem
Early diabetes screening is expensive and slow in many clinics. This
project builds a lightweight ML model that flags high-risk patients from a
handful of easy-to-measure indicators (glucose, BMI, age, etc.), which
could support a nurse or triage system in prioritizing further testing.

## 2. Dataset (Secondary Source)
**Pima Indians Diabetes Dataset** — 768 patient records, 8 features, binary
outcome (diabetic / not diabetic). Originally collected by the National
Institute of Diabetes and Digestive and Kidney Diseases.
Source used here: https://github.com/jbrownlee/Datasets

File: `data/diabetes.csv`

| Column | Meaning |
|---|---|
| Pregnancies | Number of pregnancies |
| Glucose | Plasma glucose concentration |
| BloodPressure | Diastolic blood pressure (mm Hg) |
| SkinThickness | Triceps skinfold thickness (mm) |
| Insulin | 2-hour serum insulin (mu U/ml) |
| BMI | Body mass index |
| DiabetesPedigreeFunction | Genetic risk score based on family history |
| Age | Age in years |
| Outcome | 1 = diabetic, 0 = not diabetic (target) |

## 3. Models Used (Hybrid/Ensemble)
- Logistic Regression (linear baseline)
- Random Forest (tree-based)
- K-Nearest Neighbors (distance-based)
- **Voting Ensemble** — soft-votes the three models above. This is the
  hybrid/ensemble model required by the assignment.

## 4. Evaluation
Accuracy, Precision, Recall, F1-score, and ROC-AUC are computed for every
model on a held-out 20% test set (see `results_table.csv`), so the
ensemble's performance can be compared *relative to* its individual
component models.

**Results summary:**

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---|---|---|---|---|
| KNN | 0.740 | 0.635 | **0.611** | 0.623 | 0.795 |
| Random Forest | 0.734 | **0.651** | 0.519 | 0.577 | 0.811 |
| Ensemble (Voting) | 0.734 | 0.638 | 0.556 | 0.594 | **0.814** |
| Logistic Regression | 0.708 | 0.600 | 0.500 | 0.545 | 0.813 |

No single model wins on every metric:
- **KNN** catches the most true diabetic cases (best Recall) and has the
  fewest false negatives (21) — arguably the "safest" choice for a
  screening tool, where missing a real case is the costlier mistake.
- **Random Forest** raises the fewest false alarms (best Precision).
- **The Ensemble** has the best ROC-AUC — the most balanced discriminator
  across all decision thresholds, even though it doesn't top every
  individual metric. This is the core "hybrid model" story: combining
  three different model types produces the most *consistently* strong
  performer, rather than the single best score on any one metric.

Feature importance (from Random Forest) shows Glucose and BMI as by far
the strongest predictors — consistent with the correlation heatmap from
the EDA step, and with real-world clinical knowledge about diabetes risk
factors.

## 5. Deployment (Optional)
A simple Streamlit app (`app/streamlit_app.py`) lets you type in patient
values and get a live prediction from the ensemble model. This part is
optional per the assignment brief; the core pipeline (data → models →
evaluation → visualizations) stands on its own without it.

## 6. Visualizations
- **EDA** (`plots/01`–`04`): class balance, feature distributions,
  correlation heatmap, boxplots by outcome
- **Results** (`plots/05`–`08`): model comparison bar chart, confusion
  matrices, ROC curves, feature importance

## 7. Presentation
`Diabetes_ML_Presentation.pptx` — a 12-slide deck covering the problem
statement, dataset, data cleaning approach, model/ensemble design, results,
and key takeaways, built directly from the plots and metrics above.

---

## How to Run

```bash
# 1. Set up environment (from the Diabetes-Risk-Prediction folder)
python -m venv venv
venv\Scripts\activate        # on Windows
# source venv/bin/activate   # on Mac/Linux

pip install -r requirements.txt

# 2. Run the pipeline in order
python notebooks/01_eda.py           # explore + visualize the raw data
python notebooks/02_train_model.py   # clean data, train models + ensemble
python notebooks/03_evaluate.py      # evaluate + visualize results

# 3. (Optional) launch the demo app
streamlit run app/streamlit_app.py
```

All plots are saved automatically to the `plots/` folder, and the metrics
table is saved as `results_table.csv` — both ready to drop straight into
your presentation slides.

## Project Structure