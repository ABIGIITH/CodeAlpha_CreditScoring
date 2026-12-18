# CodeAlpha_CreditScoring

Machine Learning Internship, Task 1: **Credit Scoring Model**.

## Objective
Predict whether an individual is creditworthy from past financial data.

## Approach
- Feature engineering: `debt_to_income`, `late_per_year`, one-hot encoding of categoricals, median imputation
- Models: Logistic Regression, Decision Tree, Random Forest (class-weight balanced)
- Metrics: Precision, Recall, F1-Score, ROC-AUC, plus ROC curves and feature importance

## Data
Put a CSV named `credit_data.csv` next to the script, with a binary target column called `creditworthy` (1 = good, 0 = bad). Suggested datasets: German Credit (UCI) or Give Me Some Credit (Kaggle). You can also pass a path: `python credit_scoring.py my_data.csv`.

If no CSV is found, the script generates a **synthetic** dataset so the pipeline still runs. Numbers from synthetic data are for demonstration only. Replace it with real data before reporting results.

## Run it
```bash
pip install scikit-learn pandas numpy matplotlib
python credit_scoring.py
```

## Results
Fill in after running on your real dataset (see `outputs/model_comparison.csv`, `roc_curves.png`, `feature_importance.png`).
