
import pandas as pd
import numpy as np
import joblib

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_curve,
    auc,
    precision_recall_curve,
    average_precision_score
)

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


# ============================================================
# CONFIGURATION
# ============================================================

DATA_PATH = Path(
    "data/cyber_fraud_events_with_rules.csv"
)

MODEL_DIR = Path("models")

OUTPUT_DIR = Path(
    "reports/figures"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 70)
print("CYBER-FRAUD MODEL EVALUATION")
print("=" * 70)

df = pd.read_csv(
    DATA_PATH
)

print(
    f"\nDataset shape: {df.shape}"
)


# ============================================================
# TARGET
# ============================================================

y = df["is_fraud"]


# ============================================================
# SAME FEATURE CLEANING AS TRAINING
# ============================================================

drop_columns = [

    "event_id",
    "timestamp",
    "user_id",
    "account_id",
    "card_id",
    "ip_address",
    "device_id",

    "country",

    "is_fraud",

    "attack_type",

    "risk_level",

    "cyber_risk_score",
    "behavioral_risk_score",
    "account_takeover_score",
    "authentication_risk",
    "velocity_risk",
    "card_testing_score",
    "account_targeting_score",
    "device_risk",
    "location_risk",
    "transaction_velocity_risk",

    "high_value_transaction",
    "small_transaction",
    "transaction_amount_ratio",

    "rule_alert",
    "rule_alert_type",
    "rule_severity",
    "rule_score",
    "rule_reason"
]


drop_columns = [
    column
    for column in drop_columns
    if column in df.columns
]


X = df.drop(
    columns=drop_columns
)


# ============================================================
# CATEGORICAL FEATURES
# ============================================================

categorical_columns = X.select_dtypes(
    include=["object", "string"]
).columns


if len(categorical_columns) > 0:

    X = pd.get_dummies(
        X,
        columns=categorical_columns,
        drop_first=True
    )


# ============================================================
# CLEAN DATA
# ============================================================

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X = X.fillna(0)


# ============================================================
# TRAIN / TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(

    X,
    y,

    test_size=0.20,

    random_state=42,

    stratify=y
)


# ============================================================
# TRAIN XGBOOST
# ============================================================

print(
    "\nTraining XGBoost..."
)

xgb_model = XGBClassifier(

    n_estimators=300,

    max_depth=6,

    learning_rate=0.08,

    subsample=0.85,

    colsample_bytree=0.85,

    objective="binary:logistic",

    eval_metric="logloss",

    random_state=42,

    n_jobs=-1
)


xgb_model.fit(
    X_train,
    y_train
)


xgb_probability = (
    xgb_model
    .predict_proba(X_test)[:, 1]
)


xgb_prediction = (
    xgb_probability >= 0.50
).astype(int)


# ============================================================
# TRAIN RANDOM FOREST
# ============================================================

print(
    "Training Random Forest..."
)

rf_model = RandomForestClassifier(

    n_estimators=250,

    max_depth=12,

    min_samples_leaf=2,

    random_state=42,

    n_jobs=-1,

    class_weight="balanced"
)


rf_model.fit(
    X_train,
    y_train
)


rf_probability = (
    rf_model
    .predict_proba(X_test)[:, 1]
)


rf_prediction = (
    rf_probability >= 0.50
).astype(int)


# ============================================================
# CONFUSION MATRIX — RANDOM FOREST
# ============================================================

cm = confusion_matrix(
    y_test,
    rf_prediction
)

print(
    "\nRandom Forest Confusion Matrix:"
)

print(
    cm
)


fig, ax = plt.subplots(
    figsize=(8, 7)
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=[
        "Legitimate",
        "Fraud"
    ]
)

display.plot(
    ax=ax
)

ax.set_title(
    "Random Forest — Fraud Detection Confusion Matrix"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "random_forest_confusion_matrix.png",
    dpi=300
)

plt.close()


# ============================================================
# ROC CURVES
# ============================================================

xgb_fpr, xgb_tpr, _ = roc_curve(
    y_test,
    xgb_probability
)

rf_fpr, rf_tpr, _ = roc_curve(
    y_test,
    rf_probability
)


xgb_auc = auc(
    xgb_fpr,
    xgb_tpr
)

rf_auc = auc(
    rf_fpr,
    rf_tpr
)


plt.figure(
    figsize=(9, 7)
)

plt.plot(
    xgb_fpr,
    xgb_tpr,
    label=f"XGBoost (AUC = {xgb_auc:.4f})"
)

plt.plot(
    rf_fpr,
    rf_tpr,
    label=f"Random Forest (AUC = {rf_auc:.4f})"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel(
    "False Positive Rate"
)

plt.ylabel(
    "True Positive Rate"
)

plt.title(
    "ROC Curve — Cyber-Fraud Detection"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "roc_curve_comparison.png",
    dpi=300
)

plt.close()


# ============================================================
# PRECISION-RECALL CURVES
# ============================================================

xgb_precision, xgb_recall, _ = (
    precision_recall_curve(
        y_test,
        xgb_probability
    )
)

rf_precision, rf_recall, _ = (
    precision_recall_curve(
        y_test,
        rf_probability
    )
)


xgb_ap = average_precision_score(
    y_test,
    xgb_probability
)

rf_ap = average_precision_score(
    y_test,
    rf_probability
)


plt.figure(
    figsize=(9, 7)
)

plt.plot(
    xgb_recall,
    xgb_precision,
    label=f"XGBoost (AP = {xgb_ap:.4f})"
)

plt.plot(
    rf_recall,
    rf_precision,
    label=f"Random Forest (AP = {rf_ap:.4f})"
)

plt.xlabel(
    "Recall"
)

plt.ylabel(
    "Precision"
)

plt.title(
    "Precision-Recall Curve — Cyber-Fraud Detection"
)

plt.legend()

plt.grid(
    alpha=0.25
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "precision_recall_curve.png",
    dpi=300
)

plt.close()


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

feature_importance = pd.DataFrame({

    "feature": X.columns,

    "importance": rf_model.feature_importances_

}).sort_values(

    "importance",

    ascending=False

)


top_features = (
    feature_importance
    .head(15)
    .sort_values(
        "importance"
    )
)


plt.figure(
    figsize=(10, 8)
)

plt.barh(
    top_features["feature"],
    top_features["importance"]
)

plt.xlabel(
    "Feature Importance"
)

plt.ylabel(
    "Security Feature"
)

plt.title(
    "Top Behavioral Features — Random Forest"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "feature_importance.png",
    dpi=300
)

plt.close()


# ============================================================
# ATTACK DISTRIBUTION
# ============================================================

attack_counts = (
    df["attack_type"]
    .value_counts()
)


plt.figure(
    figsize=(11, 7)
)

attack_counts.sort_values().plot(
    kind="barh"
)

plt.xlabel(
    "Number of Events"
)

plt.ylabel(
    "Attack Type"
)

plt.title(
    "Cyber-Fraud Dataset — Attack Distribution"
)

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR /
    "attack_distribution.png",
    dpi=300
)

plt.close()


# ============================================================
# SAVE EVALUATION DATA
# ============================================================

evaluation = pd.DataFrame({

    "actual": y_test.values,

    "xgboost_probability":
        xgb_probability,

    "xgboost_prediction":
        xgb_prediction,

    "random_forest_probability":
        rf_probability,

    "random_forest_prediction":
        rf_prediction

})


evaluation.to_csv(
    "models/model_evaluation_predictions.csv",
    index=False
)


# ============================================================
# COMPLETE
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "EVALUATION COMPLETE"
)

print(
    "=" * 70
)

print(
    "\nGenerated figures:"
)

print(
    "reports/figures/random_forest_confusion_matrix.png"
)

print(
    "reports/figures/roc_curve_comparison.png"
)

print(
    "reports/figures/precision_recall_curve.png"
)

print(
    "reports/figures/feature_importance.png"
)

print(
    "reports/figures/attack_distribution.png"
)

print(
    "\nEvaluation predictions saved to:"
)

print(
    "models/model_evaluation_predictions.csv"
)

