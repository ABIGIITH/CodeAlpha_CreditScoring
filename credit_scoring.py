"""
CodeAlpha ML Internship - Task 1: Credit Scoring Model
Predict creditworthiness (1 = good, 0 = bad) from financial history.

Data:
  * If you place a CSV next to this script (default: credit_data.csv) with a
    binary target column named `creditworthy`, it is used.
    Good public options: German Credit (UCI), Give Me Some Credit (Kaggle).
  * Otherwise a synthetic dataset is generated so the pipeline runs end to end.
    Replace it with a real dataset for your final submission.
"""
import os
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    RocCurveDisplay,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
OUT = "outputs"
os.makedirs(OUT, exist_ok=True)
SEED = 42
TARGET = "creditworthy"
CSV = sys.argv[1] if len(sys.argv) > 1 else "credit_data.csv"


def make_synthetic(n=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    income = rng.lognormal(10.8, 0.5, n)
    debt = income * rng.uniform(0.0, 1.2, n)
    age = rng.integers(21, 70, n)
    late_payments = rng.poisson(1.2, n)
    credit_history_years = np.clip(age - 18 - rng.integers(0, 10, n), 0, None)
    open_accounts = rng.integers(1, 15, n)
    utilization = rng.beta(2, 3, n)
    # Hidden risk score -> label (higher score = more likely creditworthy)
    score = (
        1.5 * np.log(income / 40000)
        - 2.0 * (debt / income)
        - 0.6 * late_payments
        + 0.05 * credit_history_years
        - 1.5 * utilization
        + rng.normal(0, 0.8, n)
    )
    y = (score > np.median(score) - 0.3).astype(int)
    return pd.DataFrame({
        "income": income, "debt": debt, "age": age,
        "late_payments": late_payments,
        "credit_history_years": credit_history_years,
        "open_accounts": open_accounts,
        "credit_utilization": utilization, TARGET: y,
    })


if os.path.exists(CSV):
    df = pd.read_csv(CSV)
    print(f"Loaded {CSV}: {df.shape}")
else:
    df = make_synthetic()
    print("No CSV found - using SYNTHETIC data (replace with a real dataset).")

# ----------------------------------------------------- Feature engineering
df = df.dropna(subset=[TARGET])
if {"income", "debt"} <= set(df.columns):
    df["debt_to_income"] = df["debt"] / df["income"].replace(0, np.nan)
if {"late_payments", "credit_history_years"} <= set(df.columns):
    df["late_per_year"] = df["late_payments"] / (df["credit_history_years"] + 1)
df = pd.get_dummies(df, drop_first=True)
df = df.fillna(df.median(numeric_only=True))

X, y = df.drop(columns=[TARGET]), df[TARGET]
print("Class balance:\n", y.value_counts(normalize=True).round(3), "\n")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED
)

# ----------------------------------------------------------------- Models
models = {
    "Logistic Regression": Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ]),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=5, class_weight="balanced", random_state=SEED
    ),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1
    ),
}

rows, probas = [], {}
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    probas[name] = proba
    rows.append({
        "Model": name,
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, proba),
    })

results = pd.DataFrame(rows).set_index("Model").round(4)
print("=== Test-set results ===")
print(results, "\n")
results.to_csv(f"{OUT}/model_comparison.csv")

best = results["ROC-AUC"].idxmax()
print(f"Best model by ROC-AUC: {best}")
print(classification_report(
    y_test, models[best].predict(X_test), target_names=["bad", "good"]
))

# ------------------------------------------------------------------ Plots
fig, ax = plt.subplots(figsize=(7, 6))
for name, model in models.items():
    RocCurveDisplay.from_estimator(model, X_test, y_test, name=name, ax=ax)
ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
ax.set_title("ROC curves")
plt.tight_layout()
plt.savefig(f"{OUT}/roc_curves.png", dpi=120)
plt.close()

rf = models["Random Forest"]
imp = pd.Series(rf.feature_importances_, index=X.columns).nlargest(10)
plt.figure(figsize=(8, 5))
imp[::-1].plot(kind="barh")
plt.title("Top features (Random Forest)")
plt.tight_layout()
plt.savefig(f"{OUT}/feature_importance.png", dpi=120)
plt.close()
print("Saved plots and results to ./outputs")
