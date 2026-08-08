
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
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

MODEL_DIR.mkdir(
    exist_ok=True
)


# ============================================================
# LOAD DATASET
# ============================================================

print("=" * 70)
print("AI CYBER-FRAUD MACHINE LEARNING ENGINE")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

print(
    f"\nDataset shape: {df.shape}"
)


# ============================================================
# TARGET
# ============================================================

TARGET = "is_fraud"


if TARGET not in df.columns:
    raise ValueError(
        f"Target column '{TARGET}' was not found."
    )


y = df[TARGET]


# ============================================================
# REMOVE IDENTIFIERS, TARGET, ATTACK LABEL
# AND DERIVED DETECTION OUTPUTS
#
# IMPORTANT:
# We intentionally remove risk/rule outputs here.
# Otherwise the ML model would learn from decisions
# that were already calculated using the same behavioral
# signals we are trying to evaluate.
# ============================================================

drop_columns = [

    # --------------------------------------------------------
    # Identifiers
    # --------------------------------------------------------

    "event_id",
    "timestamp",
    "user_id",
    "account_id",
    "card_id",
    "ip_address",
    "device_id",

    # --------------------------------------------------------
    # High-cardinality contextual field
    # --------------------------------------------------------

    "country",

    # --------------------------------------------------------
    # Target
    # --------------------------------------------------------

    "is_fraud",

    # --------------------------------------------------------
    # Attack label
    #
    # This is the answer we are trying to predict.
    # --------------------------------------------------------

    "attack_type",

    # --------------------------------------------------------
    # Risk-engine outputs
    # --------------------------------------------------------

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

    # --------------------------------------------------------
    # Rule-engine outputs
    # --------------------------------------------------------

    "rule_alert",
    "rule_alert_type",
    "rule_severity",
    "rule_score",
    "rule_reason"
]


# Only remove columns that actually exist
drop_columns = [
    column
    for column in drop_columns
    if column in df.columns
]


X = df.drop(
    columns=drop_columns
)


# ============================================================
# HANDLE CATEGORICAL FEATURES
# ============================================================

categorical_columns = X.select_dtypes(
    include=["object", "string"]
).columns


if len(categorical_columns) > 0:

    print(
        "\nCategorical features:"
    )

    print(
        list(categorical_columns)
    )

    X = pd.get_dummies(
        X,
        columns=categorical_columns,
        drop_first=True
    )


# ============================================================
# CLEAN NUMERIC DATA
# ============================================================

X = X.replace(
    [np.inf, -np.inf],
    np.nan
)

X = X.fillna(0)


# ============================================================
# DATASET SUMMARY
# ============================================================

print(
    f"\nFeature matrix: {X.shape}"
)

print(
    f"Fraud cases: {y.sum():,}"
)

print(
    f"Legitimate cases: {(y == 0).sum():,}"
)

print(
    f"Fraud rate: {y.mean() * 100:.2f}%"
)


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


print(
    f"\nTraining records: {len(X_train):,}"
)

print(
    f"Testing records: {len(X_test):,}"
)


# ============================================================
# EVALUATION FUNCTION
# ============================================================

def evaluate_model(
    model_name,
    y_true,
    predictions,
    probabilities
):

    accuracy = accuracy_score(
        y_true,
        predictions
    )

    precision = precision_score(
        y_true,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        y_true,
        probabilities
    )

    matrix = confusion_matrix(
        y_true,
        predictions
    )

    print(
        f"\n{model_name}"
    )

    print(
        f"Accuracy : {accuracy:.4f}"
    )

    print(
        f"Precision: {precision:.4f}"
    )

    print(
        f"Recall   : {recall:.4f}"
    )

    print(
        f"F1 Score : {f1:.4f}"
    )

    print(
        f"ROC-AUC  : {roc_auc:.4f}"
    )

    print(
        "\nConfusion Matrix:"
    )

    print(
        matrix
    )

    return {

        "model": model_name,

        "accuracy": accuracy,

        "precision": precision,

        "recall": recall,

        "f1": f1,

        "roc_auc": roc_auc
    }


# ============================================================
# XGBOOST
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "TRAINING XGBOOST"
)

print(
    "=" * 70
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


xgb_results = evaluate_model(

    "XGBoost",

    y_test,

    xgb_prediction,

    xgb_probability
)


# ============================================================
# RANDOM FOREST
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "TRAINING RANDOM FOREST"
)

print(
    "=" * 70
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


rf_results = evaluate_model(

    "Random Forest",

    y_test,

    rf_prediction,

    rf_probability
)


# ============================================================
# MODEL COMPARISON
# ============================================================

results = pd.DataFrame([

    xgb_results,

    rf_results

])


print(
    "\n" + "=" * 70
)

print(
    "MODEL COMPARISON"
)

print(
    "=" * 70
)

print(
    results.to_string(
        index=False
    )
)


# ============================================================
# SELECT BEST MODEL
# ============================================================

if (
    xgb_results["f1"]
    >= rf_results["f1"]
):

    best_model = xgb_model

    best_name = "XGBoost"

    best_probability = (
        xgb_probability
    )

else:

    best_model = rf_model

    best_name = "Random Forest"

    best_probability = (
        rf_probability
    )


print(
    f"\nBest model: {best_name}"
)


# ============================================================
# SAVE MODEL
# ============================================================

model_path = (
    MODEL_DIR /
    "cyber_fraud_model.pkl"
)

joblib.dump(
    best_model,
    model_path
)


# ============================================================
# SAVE FEATURE NAMES
# ============================================================

feature_path = (
    MODEL_DIR /
    "feature_names.pkl"
)

joblib.dump(
    list(X.columns),
    feature_path
)


print(
    f"\nModel saved to: {model_path}"
)

print(
    f"Features saved to: {feature_path}"
)


# ============================================================
# FEATURE IMPORTANCE
# ============================================================

importance = (
    best_model
    .feature_importances_
)


feature_importance = pd.DataFrame({

    "feature": X.columns,

    "importance": importance

}).sort_values(

    "importance",

    ascending=False

)


print(
    "\nTop 20 Security Features:"
)

print(
    feature_importance
    .head(20)
    .to_string(index=False)
)


# ============================================================
# SAVE FEATURE IMPORTANCE
# ============================================================

feature_importance.to_csv(

    MODEL_DIR /
    "feature_importance.csv",

    index=False
)


# ============================================================
# SAVE MODEL COMPARISON
# ============================================================

results.to_csv(

    MODEL_DIR /
    "model_comparison.csv",

    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print(
    "\n" + "=" * 70
)

print(
    "TRAINING COMPLETE"
)

print(
    "=" * 70
)

print(
    f"Best model : {best_name}"
)

print(
    f"F1 Score   : "
    f"{results.loc[results['model'] == best_name, 'f1'].iloc[0]:.4f}"
)

print(
    f"ROC-AUC    : "
    f"{results.loc[results['model'] == best_name, 'roc_auc'].iloc[0]:.4f}"
)

print(
    "\nSaved files:"
)

print(
    "  models/cyber_fraud_model.pkl"
)

print(
    "  models/feature_names.pkl"
)

print(
    "  models/feature_importance.csv"
)

print(
    "  models/model_comparison.csv"
)
