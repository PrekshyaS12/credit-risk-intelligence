# Credit Risk Intelligence System

A machine learning web application that predicts the probability whether a loan applicant defaults on their payments or not based on several factors including their financial behaviour pattern. Every prediction comes with a SHAP-based explanation showing exactly which factors drove that specific decision.

## Domain
Banking / Financial Risk

## Dataset
Give Me Some Credit — Kaggle
150,000 rows, 11 features

## Problem Statement
Predicting the probability whether a borrower will experience financial distress within the next 2 years.

## Steps Performed
1. Data Loading and Exploration
2. Data Cleaning — missing values, duplicates, outliers
3. Exploratory Data Analysis
4. Time Series Analysis
5. Feature Engineering
6. Model Training — Logistic Regression, Decision Tree, Random Forest, XGBoost
7. Hyperparameter Tuning — GridSearchCV
8. Model Evaluation — Accuracy, Precision, Recall, F1, AUC
9. **Model Explainability — SHAP (global feature importance + per-prediction waterfall plots)**
10. Deployment — Streamlit + Flask API

### Column and Description

target = did the loan borrower default? 1 = yes, 0 = no
revolving_utilization = How much of their credit card limit are they using?
age = age of borrower
late_30_59_days = How many times were they 30-59 days late on a payment in last 2 years
debt_ratio = What % of their income goes to paying debts
monthly_income = How much they earn per month in USD
open_credit_lines = How many active loan or credit cards they have
late_90_days = How many times were they 90+ days late -very serious
real_estate_loans = How many mortgages or property loans they have
late_60_89_days = How many times were they 60-89 days late
num_dependents = How many people depend on them financially

## Models Used
| Model | Accuracy |
|---|---|
| Logistic Regression | 0.80 |
| Decision Tree | 0.90 |
| Random Forest | 0.93 |
| XGBoost | 0.93 |

XGBoost was selected as the final model based on the precision-recall tradeoff for high-risk loan detection, achieving an AUC-ROC of 0.87.

## Explainability

Accuracy alone isn't enough for a model that decides whether to approve or reject someone's loan — a real credit risk system needs to be able to justify its decisions. This project uses **SHAP (SHapley Additive exPlanations)** for two levels of interpretability:

- **Global feature importance** (in the notebook): a SHAP summary plot across the full test set, showing which features drive default risk overall and in which direction.
- **Per-prediction explanation** (in the live app): every time a prediction is made, a SHAP waterfall plot shows exactly which of *that applicant's* specific values pushed their risk score up or down, and by how much — starting from the model's average prediction across all applicants.

This turns the model from a black-box score into something a loan officer could actually use to explain a decision.

## How to Run

### 1. Install dependencies
pip install -r requirements.txt

### 2. Run Streamlit app
cd app
streamlit run streamlit_app.py

### 3. Run Flask API
cd app
python flask_api.py

### 4. Test Flask API
curl -X POST http://127.0.0.1:5000/predict \
-H "Content-Type: application/json" \
-d '{"revolving_utilization": 0.1, "age": 45,
     "late_30_59_days": 0, "debt_ratio": 0.1,
     "monthly_income": 8000, "open_credit_lines": 3,
     "late_90_days": 0, "real_estate_loans": 1,
     "late_60_89_days": 0, "num_dependents": 1}'

## Tech Stack
- Python
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn
- XGBoost
- SHAP
- Streamlit
- Flask

## Project By
Prekshya Siwakoti